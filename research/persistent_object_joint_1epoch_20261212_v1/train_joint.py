"""Eight-GPU full-task joint training, one epoch, three controlled arms."""
import argparse,datetime,gc,hashlib,json,os,random,shutil,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.utils.data.distributed import DistributedSampler
from common import ROOT,create,write,sha,core_hash,family_hashes,seed
from streamid.data import SequenceDataset,move_batch
from streamid.recipe import parameter_groups
from streamid.training import step
from streamid.formal_train import average_gradients,aggregate
from streamid.checkpoint_shards import save_sharded,load_sharded
from streamid.logging import Logger
from local_perceptual import load_local_lpips

def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
def restore_rng(row):
    random.setstate(row['python']);np.random.set_state(row['numpy']);torch.set_rng_state(row['cpu']);torch.cuda.set_rng_state(row['cuda'])

def tree_hash(value):
    h=hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):
            h.update(str((v.dtype,tuple(v.shape))).encode());h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,np.ndarray):h.update(str((v.dtype,v.shape)).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):h.update(repr(k).encode());visit(v[k])
        elif isinstance(v,(list,tuple)):
            h.update(type(v).__name__.encode())
            for x in v:visit(x)
        else:h.update(repr(v).encode())
    visit(value);return h.hexdigest()

def save(run,model,optimizer,current,epoch,offset,pin):
    optimizer.zero_grad(set_to_none=True);model.reset();gc.collect();torch.cuda.empty_cache()
    save_sharded(run,model,optimizer,current,epoch,offset,pin,model.c.to_dict(),rng_state())

def verify_training_contract(row,model,rank,current,run):
    assert row['camera/GT_camera_used']==0 and row['camera/render_only_scale']==1
    assert row['supervision/RGB_pairs']==5 and row['supervision/depth_pairs']==3 and row['supervision/global_context_mask_pairs']==2
    assert all(p.grad is None for p in model.backbone.teacher.parameters())
    for family in ('objects','identity','reconstruction','backbone'):
        assert row['grad/'+family]>0,('No learning gradient',family,rank,current)
    if model.arm=='C':
        grads=[p.grad for p in model.objects.persistent_state.parameters() if p.grad is not None]
        assert grads and any(bool(g.abs().sum()>0) for g in grads),'No updater gradient'
    write(run/f'GPU_STEP_{current}_rank{rank}.json',dict(status='PASS',metrics=row,rank=rank,step=current,
        trainable_teacher=False,full_RGB_and_camera_gradients=current==1))

@torch.no_grad()
def inference_gate(model,arm,rank,run):
    from PIL import Image
    from data_adapter import read_sample
    model.eval();model.reset();plan=json.loads((ROOT/'PLAN.json').read_text());sample=read_sample(plan['validation']['indices'][rank])
    outputs=[model.step(sample['RGB'][pos:pos+1].cuda()) for pos in sample['context_positions']]
    for out in outputs:
        for name in ('object_tokens','class_logits','token_membership'):assert torch.isfinite(out[name]).all()
        ids=out['global_ids'][out['local_prediction']['kept']]
        assert ids.unique().numel()==ids.numel() and bool(((ids>=0)&(ids<model.c.id_slots)).all())
    del outputs
    # A prediction-only stress fixture exercises history even if the fresh
    # model still emits only Stuff. It is NOT a production/oracle result.
    seeded=False;history_rows=0;associated=0
    if arm!='A':
        model.reset();image=sample['RGB'][sample['context_positions'][0]:sample['context_positions'][0]+1].cuda()
        first=model.forward_frame(image[:,None]);model.append_predicted(first)
        if not model.objects.persistent_state.memory.states:
            meta=first['query_support'][0];d=meta['num_superpoints'];assert d>0
            q=int(first['class_logits'][0,0,:d,2:20].softmax(-1).amax(-1).argmax())
            feature=first['object_tokens'][0,0,q];prob=first['class_logits'][0,0,q].softmax(-1)
            ids=torch.tensor([0],device=feature.device);valid=torch.ones(1,device=feature.device,dtype=torch.bool)
            votes=prob[None,:20].clone();votes[:,:2]=0
            model.memory.append(feature[None],ids,valid,votes,prob.max()[None],0)
            model.objects.persistent_state.memory.commit(0,feature,meta['query_centers'][q],prob,float(prob.max()),0,True);seeded=True
        second=model.step(sample['RGB'][sample['context_positions'][1]:sample['context_positions'][1]+1].cuda())
        history_rows=len(second['query_support'][0]['persistent_ids']);associated=int(second['query_support'][0]['observed_states'].sum());assert history_rows>0
        del first,second,image
    del sample;model.reset();gc.collect();torch.cuda.empty_cache()
    # Causal16 on predeclared StageA scenes, no holdout or labels.
    seq=[x for x in json.loads((ROOT/'SEQUENCE_PLAN.json').read_text())['sequences'] if x['split']=='stageA'][rank%2]
    scene=Path(seq['scene_root']);audit=json.loads(Path(seq['data_audit']).read_text())
    for frame in seq['frames'][:16]:
        rel=f'color/{frame}.jpg';st=(scene/rel).stat();expected=audit['files'][rel]
        assert st.st_size==expected['size'] and st.st_mtime_ns==expected['mtime_ns']
        with Image.open(scene/rel) as im:rgb=torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1).float()[None].cuda()/255
        out=model.step(rgb);ids=out['global_ids'][out['local_prediction']['kept']]
        assert ids.unique().numel()==ids.numel() and bool(((ids>=0)&(ids<model.c.id_slots)).all())
        assert sum(len(r['tokens']) for r in model.scene_records)==model.time*model.c.tokens_per_frame
        assert torch.isfinite(out['token_membership']).all()
        del out,rgb
    write(run/f'INFERENCE_rank{rank}.json',dict(status='PASS',RGB_only_frames=18,causal16=True,
        separate_prediction_seeded_stress_fixture=seeded,persistent_rows_exercised=history_rows,persistent_observed_rows=associated,
        no_GT_in_formal_forward=True,duplicate_ID_commits=0))
    model.reset();model.train();gc.collect();torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=('A','B','C'),required=True);parser.add_argument('--phase',choices=('gate','train'),required=True);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl',timeout=datetime.timedelta(hours=4))
    run=ROOT/('gates' if args.phase=='gate' else 'runs')/args.arm;run.mkdir(parents=True,exist_ok=True);current=0;logger=None
    try:
        if (run/'COMPLETE.json').exists():raise RuntimeError('Completed run retained; no repeat')
        if args.phase=='train':
            gate=json.loads((ROOT/'ALL_GATES_PASSED.json').read_text());assert gate['status']=='PASS' and gate['source_seal_sha256']==sha(ROOT/'CODE_SNAPSHOT.json')
            if (run/'STARTED.json').exists() and not args.resume:raise RuntimeError('Existing run requires explicit resume')
        protocol=json.loads((ROOT/'DATA_PROTOCOL.json').read_text());assert sha(protocol['manifest'])==protocol['sha256']
        data=SequenceDataset(protocol['manifest'],'train',ROOT/'runtime/data_cache')
        sampler=DistributedSampler(data,num_replicas=world,rank=rank,shuffle=True,seed=42,drop_last=False);sampler.set_epoch(0)
        assert len(data)==8337 and len(sampler)==1043
        model=create(args.arm);parameters=[p for p in model.parameters() if p.requires_grad]
        initial_core=core_hash(model);initial_families=family_hashes(model)
        teacher_versions=[p._version for p in model.backbone.teacher.parameters()]
        write(run/f'INITIAL_rank{rank}.json',dict(status='PASS',arm=args.arm,core_sha256=initial_core,trainable_parameters=sum(p.numel() for p in parameters),
            full_task_training=True,task_checkpoint_loaded=False,B0c_loaded=False,teacher_frozen=True,epochs=1,updates=1043,
            zero_residual=(args.arm!='C' or bool((model.objects.persistent_state.delta[-1].weight==0).all() and (model.objects.persistent_state.delta[-1].bias==0).all()))))
        optimizer=ZeroRedundancyOptimizer(parameter_groups(model),optimizer_class=torch.optim.AdamW,lr=model.c.learning_rate,betas=(.9,.95),eps=1e-8,foreach=False)
        perceptual=load_local_lpips('cuda');official=json.loads((ROOT/'OFFICIAL_WEIGHTS.json').read_text())['sha256'];offset=0
        if args.resume:
            assert args.phase=='train'
            saved=load_sharded(run,model,optimizer,official,model.c.to_dict());current=saved['step'];offset=saved['offset'];epoch=saved['epoch'];restore_rng(saved['rng'])
            assert epoch*len(sampler)+offset==current
            if epoch==1:offset=len(sampler)
            write(run/f'RESUMED_rank{rank}.json',dict(step=current,offset=offset,optimizer_and_rng_restored=True,budget=1043))
        if rank==0:
            write(run/'STARTED.json',dict(arm=args.arm,phase=args.phase,world=8,batch=8,windows=8337,padded_windows=8344,padding=7,
                epochs=1,budget=1043,resume_step=current,shared_core_sha256=initial_core,initialization='official pretrained teacher and copied student heads; fresh task weights; no89557/B0c'))
            logger=Logger(run,resume_step=current if current else None,tensorboard_directory=None)
        dist.barrier();model.train();tick=time.time()
        if args.phase=='train' and current==0:
            from joint_eval import evaluate_split
            evaluate_split(model,args.arm,0,'stageA',json.loads((ROOT/'PLAN.json').read_text())['validation']['indices'])
        for position,index in enumerate(sampler):
            if position<offset:continue
            batch=move_batch(data[index],'cuda');schedule_index=[0,521,1042][current] if args.phase=='gate' else current
            row,details=step(model,batch,optimizer,perceptual,gradient_sync=lambda:average_gradients(parameters,world),update_index=schedule_index,total_updates=1043,
                rgb_gradient_audit=args.phase=='gate' and current==0)
            current+=1
            assert teacher_versions==[p._version for p in model.backbone.teacher.parameters()]
            if args.phase=='gate':verify_training_contract(row,model,rank,current,run)
            merged=aggregate(row)
            if logger:logger.add(current,dict(merged,elapsed_seconds=time.time()-tick,epoch=1))
            del row,details,batch;model.reset()
            if args.phase=='gate' and current==3:break
            if args.phase=='train' and current in (1,100,300,500,750,1000,1043):
                save(run,model,optimizer,current,1 if current==1043 else 0,0 if current==1043 else position+1,official)
            if args.phase=='train' and current in (100,300,500,1043):
                from joint_eval import evaluate_split
                optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
                evaluate_split(model,args.arm,current,'stageA',json.loads((ROOT/'PLAN.json').read_text())['validation']['indices'])
        optimizer.zero_grad(set_to_none=True);model.reset();gc.collect();torch.cuda.empty_cache();dist.barrier()
        if args.phase=='gate':
            assert current==3
            after=family_hashes(model);assert all(after[k]!=v for k,v in initial_families.items()),'A task family did not update'
            gathered=[None]*world;dist.all_gather_object(gathered,after);assert all(x==after for x in gathered),'Parameters differ across ranks'
            write(run/f'UPDATES_rank{rank}.json',dict(status='PASS',families_changed=list(after),parameters_synchronized=True))
            before_optimizer=tree_hash(optimizer.optim.state_dict());before_rng=tree_hash(rng_state())
            save(run,model,optimizer,3,0,3,official)
            # Deliberately corrupt a live parameter, a local Adam moment and
            # each RNG stream, so a no-op restore cannot pass the roundtrip.
            with torch.no_grad():parameters[0].flatten()[0].add_(1.)
            for state in optimizer.optim.state.values():
                if 'exp_avg' in state:
                    state['exp_avg'].flatten()[0].add_(1.);break
            random.random();np.random.rand();torch.rand(1);torch.rand(1,device='cuda')
            saved=load_sharded(run,model,optimizer,official,model.c.to_dict());assert saved['step']==3
            restore_rng(saved['rng']);assert tree_hash(rng_state())==before_rng
            assert tree_hash(optimizer.optim.state_dict())==before_optimizer
            assert family_hashes(model)==after
            assert len(optimizer.optim.state)>0
            write(run/f'RESTORE_rank{rank}.json',dict(status='PASS',optimizer_local_partition=True,RNG_restored=True,model_values_restored=True,step=3))
            inference_gate(model,args.arm,rank,run)
            from joint_eval import evaluate_split
            evaluate_split(model,args.arm,3,'gate_stageA',json.loads((ROOT/'PLAN.json').read_text())['validation']['indices'][:8])
            dist.barrier()
            if rank==0:
                write(run/'COMPLETE.json',dict(status='PASS',arm=args.arm,world=8,updates=3,shared_core_sha256=initial_core,source_seal_sha256=sha(ROOT/'CODE_SNAPSHOT.json'),
                    full_RGB_and_understanding_gradients=True,checkpoint_restore=True,causal_RGB_inference=True,trainable_teacher=False))
                marker=json.loads((run/'CHECKPOINT.json').read_text());directory=Path(marker['directory'])
                assert directory.parent.resolve()==(run/'checkpoints').resolve() and not directory.is_symlink()
                shutil.rmtree(directory);(run/'CHECKPOINT.json').unlink()
            dist.barrier()
        else:
            assert current==1043
            from joint_eval import evaluate_split,evaluate_long
            plan=json.loads((ROOT/'PLAN.json').read_text())
            evaluate_split(model,args.arm,current,'stageA',plan['validation']['indices'])
            evaluate_split(model,args.arm,current,'holdout',plan['independent_holdout']['indices'])
            evaluate_long(model,args.arm,current)
            if rank==0:write(run/'COMPLETE.json',dict(status='COMPLETED',arm=args.arm,world=8,epochs=1,updates=1043,windows=8337,checkpoint=str(run/'CHECKPOINT.json'),seconds=time.time()-tick))
            dist.barrier()
    except Exception:
        write(run/f'FAILED_rank{rank}.json',dict(step=current,arm=args.arm,phase=args.phase,traceback=traceback.format_exc()));raise
    finally:
        if logger:logger.close()
        if dist.is_initialized():dist.destroy_process_group()

if __name__=='__main__':main()
