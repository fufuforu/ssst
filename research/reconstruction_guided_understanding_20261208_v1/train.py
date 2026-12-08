"""Same four-epoch A2 objectives, frozen geometry/B0c, causal predicted training history."""
import os,sys,json,random,time,gc,datetime,traceback
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.utils.data.distributed import DistributedSampler
from common import ROOT,VARIANTS,load,seed,sha,write,frozen_hash
from streamid.data import SequenceDataset,move_batch
from streamid.losses import understanding_loss,teacher_forced_scene
from streamid.training import global_mask_loss
from streamid.recipe import schedule
from streamid.evaluation_cameras import auxiliary_camera_prediction,render_cameras_from_auxiliary
from streamid.checkpoint_shards import cpu,atomic_save
from streamid.formal_train import average_gradients

def objective(model,batch):
    c=model.c;truth=batch['supervision'];n=2
    with torch.no_grad():poses,intr=auxiliary_camera_prediction(model.backbone,truth['rgb'],camera_gradients=False)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        result=model(batch['inputs']['images'][None]);geometry=result['geometry'];k=geometry['intrinsics'].clone();k[...,:2,:]*=c.image_size/c.backbone_size
        local_truth=dict(c2w=geometry['c2w'][0].detach(),k=k[0].detach(),semantic=truth['semantic'][:2],instance=truth['instance'][:2])
        terms,diagnostic=understanding_loss(model,result,local_truth,model.renderer)
        _,channels=teacher_forced_scene(result,diagnostic,c.id_slots)
        # Same OME and teacher-forced loss rendering as89557. No GT feeds the guided forward.
        scenes,stats=model.training_scenes(result,channels)
        with torch.no_grad():
            cameras,render_k,gauge=render_cameras_from_auxiliary(geometry['c2w'][0],k[0],poses,intr,[0,1],[2,3],c.image_size,c.backbone_size)
        assert not gauge['uses_GT']
        nb_render=model.renderer(scenes[-1]['gaussians'],scenes[-1]['channels'],cameras[None,2:],render_k[None,2:],detach_geometry_for_masks=True)
        nb,nd=global_mask_loss(nb_render['masks'][0],truth['semantic'][2:],truth['instance'][2:],diagnostic['id']['mapping'],c.id_slots)
        global_terms=[]
        for j in [0,1]:
            rendered=model.renderer(scenes[-1]['gaussians'],scenes[-1]['channels'],geometry['c2w'][:,j:j+1],k[:,j:j+1],detach_geometry_for_masks=True)
            global_terms.append(global_mask_loss(rendered['masks'][0],truth['semantic'][j:j+1],truth['instance'][j:j+1],diagnostic['id']['mapping'],c.id_slots))
        gb=torch.stack([x[0] for x in global_terms]).mean();gd=torch.stack([x[1] for x in global_terms]).mean()
        total=terms['total']+c.lambda_mask*(c.novel_mask_weight*(c.mask_bce_weight*nb+c.mask_dice_weight*nd)+c.global_mask_weight*(c.mask_bce_weight*gb+c.mask_dice_weight*gd))
        total=total+sum(p.sum()*0 for p in model.objects.parameters() if p.requires_grad)
        # All RGB/SSIM/LPIPS/depth/distillation/opacity/geometry losses are constants
        # for this trainable scope: routing is discrete and GS/camera heads are frozen.
        # They are not new losses and cannot update the understanding parameters.
    if not torch.isfinite(total):raise FloatingPointError('Nonfinite original understanding objective')
    return total,dict(**{key:float(v.detach()) for key,v in terms.items()},novel_mask_bce=float(nb),novel_mask_dice=float(nd),global_mask_bce=float(gb),global_mask_dice=float(gd),queries=[int(x.sum()) for x in result['query_valid'][0]],history_stats=dict(getattr(getattr(model.objects,'history_guidance',None),'stats',{}))),result

def trainable_state(model):return {name:p.detach().cpu() for name,p in model.objects.named_parameters() if p.requires_grad}

def save(run,model,optimizer,step,epoch,offset,rank,world):
    folder=run/'checkpoints'/f'step_{step:06d}';folder.mkdir(parents=True,exist_ok=True)
    names={id(p):name for name,p in model.named_parameters()}
    partition=[[names[id(p)] for p in group['params']] for group in optimizer.optim.param_groups]
    atomic_save(dict(optimizer=cpu(optimizer.optim.state_dict()),partition=partition,step=step,world=world,rank=rank,
        python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),folder/f'rank{rank}.pt')
    if rank==0:atomic_save(dict(trainable_objects=trainable_state(model),step=step,epoch=epoch,offset=offset,variant=run.name,world=world),folder/'objects.pt')
    dist.barrier()
    if rank==0:
        write(run/'CHECKPOINT.json',dict(step=step,epoch=epoch,offset=offset,world=world,directory=str(folder)))
        # Only delete older checkpoints of THIS new run after the new one is committed.
        import shutil
        for old in (run/'checkpoints').glob('step_*'):
            if old.name>=folder.name or old.is_symlink():continue
            assert old.resolve().parent==(run/'checkpoints').resolve() and not any(p.is_symlink() for p in old.rglob('*'))
            shutil.rmtree(old)
    dist.barrier()

def main():
    variant=sys.argv[1];assert variant in VARIANTS;smoke='--smoke' in sys.argv
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(4)
    dist.init_process_group('nccl',timeout=datetime.timedelta(hours=8));seed()
    run=ROOT/('validation/smoke' if smoke else 'run')/variant;run.mkdir(parents=True,exist_ok=True);step=0
    try:
        if (run/'COMPLETE.json').exists():
            receipt=json.loads((run/'COMPLETE.json').read_text());assert receipt['updates']==4172 and sha(receipt['checkpoint'])==receipt['sha256'];return
        if not smoke:
            gate=json.loads((ROOT/'validation/GPU_GATE_COMPLETE.json').read_text());assert gate['passed']
        model=load(variant);model.train();frozen_before=frozen_hash(model)
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for n,p in named]
        assert all(n.startswith('objects.') for n,p in named) and all(not p.requires_grad for p in model.identity.parameters())
        groups=[dict(params=[p for n,p in named if (p.ndim>1)==decay],weight_decay=.05 if decay else 0.) for decay in [True,False]]
        optimizer=ZeroRedundancyOptimizer(groups,optimizer_class=torch.optim.AdamW,lr=1e-4,betas=(.9,.95),eps=1e-8,foreach=False)
        protocol=json.loads((ROOT/'DATA_PROTOCOL.json').read_text());assert sha(protocol['manifest'])==protocol['sha256']
        dataset=SequenceDataset(protocol['manifest'],'train',ROOT/'runtime/data_cache');assert len(dataset)==8337
        sampler=DistributedSampler(dataset,num_replicas=world,rank=rank,shuffle=True,seed=42,drop_last=False);assert len(sampler)*4==4172
        epoch0=offset=0
        if (run/'CHECKPOINT.json').exists():
            receipt=json.loads((run/'CHECKPOINT.json').read_text());folder=Path(receipt['directory']);assert receipt['world']==world
            ck=torch.load(folder/'objects.pt',map_location='cpu',weights_only=False,mmap=True)
            expected={n for n,p in model.objects.named_parameters() if p.requires_grad};assert set(ck['trainable_objects'])==expected
            model.objects.load_state_dict(ck['trainable_objects'],strict=False)
            local=torch.load(folder/f'rank{rank}.pt',map_location='cpu',weights_only=False)
            names={id(p):n for n,p in model.named_parameters()};assert local['partition']==[[names[id(p)] for p in g['params']] for g in optimizer.optim.param_groups]
            optimizer.optim.load_state_dict(local['optimizer']);random.setstate(local['python']);np.random.set_state(local['numpy']);torch.set_rng_state(local['cpu']);torch.cuda.set_rng_state(local['cuda'])
            step=ck['step'];epoch0=ck['epoch'];offset=ck['offset'];assert step==local['step']==receipt['step'];del ck,local
        elif (run/'STARTED.json').exists():raise RuntimeError('Missing committed recovery; inspect rather than restart')
        initial={n:p.detach().clone() for n,p in named} if smoke else None
        if rank==0:write(run/'STARTED.json',dict(variant=variant,updates=4172,world=8,epochs=4,windows=8337,seed=42,frozen_sha256=frozen_before,trainable=[n for n,p in named],trainable_parameters=sum(p.numel() for p in params),resume_step=step))
        tick=time.time()
        for epoch in range(epoch0,4):
            sampler.set_epoch(epoch)
            for position,index in enumerate(sampler):
                if epoch==epoch0 and position<offset:continue
                batch=move_batch(dataset[index],'cuda');optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:group['lr']=schedule(step,4172)['lr']
                torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                loss,details,result=objective(model,batch);loss.backward();average_gradients(params,world)
                assert all(p.grad is None for n,p in model.named_parameters() if not p.requires_grad)
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
                norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm);optimizer.step();step+=1
                row=dict(step=step,epoch=epoch,position=position,index=int(index),loss=float(loss),gradient_norm=float(norm),seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),details=details)
                with (run/f'train_rank{rank}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                if smoke and step>=3:
                    changed=[n for n,p in named if not torch.equal(p,initial[n])]
                    assert any(n.startswith('objects.layers.') for n in changed)
                    assert any(n.startswith('objects.classifier.') for n in changed)
                    assert any(n.startswith('objects.object_projection.') for n in changed)
                    if variant!='U0':assert any(n.startswith('objects.history_guidance.') for n in changed)
                    assert frozen_hash(model)==frozen_before
                    dest=run/f'roundtrip_rank{rank}.pt';atomic_save(trainable_state(model),dest);reloaded=torch.load(dest,map_location='cpu',weights_only=False)
                    assert all(torch.equal(reloaded[n],p.detach().cpu()) for n,p in model.objects.named_parameters() if p.requires_grad)
                    model.eval();model.reset()
                    with torch.no_grad():
                        f0=model.step(batch['inputs']['images'][:1]);f1=model.step(batch['inputs']['images'][1:2])
                    write(ROOT/f'validation/{variant}_TRAIN_rank{rank}.json',dict(passed=True,variant=variant,steps=3,changed=changed,frozen_unchanged=True,checkpoint_roundtrip=True,RGB_only_step=True,GPU=torch.cuda.get_device_name(),seconds=time.time()-tick))
                    dist.barrier();return
                del batch,loss,result;model.reset();gc.collect()
                if not smoke and (step%500==0 or position+1==len(sampler)):
                    ep,off=(epoch+1,0) if position+1==len(sampler) else (epoch,position+1)
                    save(run,model,optimizer,step,ep,off,rank,world)
        assert step==4172 and frozen_hash(model)==frozen_before
        import hashlib
        head_hash=hashlib.sha256()
        for n,p in named:head_hash.update(n.encode());head_hash.update(p.detach().cpu().contiguous().numpy().tobytes())
        write(run/f'COMPLETE_rank{rank}.json',dict(passed=True,updates=step,world=world,frozen_unchanged=True,frozen_sha256=frozen_before,trainable_sha256=head_hash.hexdigest(),seconds=time.time()-tick))
        dist.barrier()
        if rank==0:
            checkpoint=run/'checkpoints/step_004172/objects.pt'
            assert all(json.loads((run/f'COMPLETE_rank{k}.json').read_text())['passed'] and json.loads((run/f'COMPLETE_rank{k}.json').read_text())['trainable_sha256']==head_hash.hexdigest() for k in range(8))
            write(run/'COMPLETE.json',dict(status='COMPLETED',variant=variant,updates=4172,epochs=4,world=8,checkpoint=str(checkpoint),sha256=sha(checkpoint),frozen_unchanged=True))
        dist.barrier()
    except Exception:write(run/f'FAILED_rank{rank}.json',dict(step=step,traceback=traceback.format_exc()));raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()
