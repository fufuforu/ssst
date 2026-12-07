"""Four matched identity-only continuations of89557; frozen front shared exactly."""
import os,sys,json,random,time,datetime,traceback,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from ria_common import ROOT,VARIANTS,load,make_heads,write,digest,id_loss
from streamid.data import SequenceDataset,move_batch
from streamid.identity import teacher_labels
from streamid.losses import frame_loss
from streamid.ome import record_from_frame
from streamid.rendering import global_channels
from streamid.recipe import schedule
from streamid.evaluation_cameras import auxiliary_camera_prediction

def extract(model,batch):
    """Training labels only; no GT geometry. Unmodified frontend, frozen eval mode."""
    rows=[];matches=[];model.reset();c=model.c
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        # Preserve2Context+2Novel causal auxiliary camera traversal of baseline.
        auxiliary_camera_prediction(model.backbone,batch['supervision']['rgb'],camera_gradients=False)
        for t,image in enumerate(batch['inputs']['images']):
            r=model(image[None,None],streaming=True);rows.append(r)
            k=r['geometry']['intrinsics'].clone();k[...,:2,:]*=c.image_size/c.backbone_size
            render=model.renderer(r['gaussians'][:,0],r['gaussian_membership'][:,0],r['geometry']['c2w'],k)
            matches.append(frame_loss(r['class_logits'][0,0],render['masks'][0,0],batch['supervision']['semantic'][t],batch['supervision']['instance'][t],c,r['query_valid'][0,0],r['query_support'][0]))
    # Original teacher label permutation and original per-positive-query supervision.
    width=max(len(m['matched_ids']) for m in matches)
    pad=lambda x,v:torch.nn.functional.pad(x,(0,width-len(x)),value=v)
    gt=torch.stack([pad(m['matched_ids'],0) for m in matches]);valid=torch.stack([pad(m['thing_valid'],False) for m in matches])
    memory,target,_=teacher_labels(gt,valid,c.id_slots,None)
    records=[]
    for t,(r,m) in enumerate(zip(rows,matches)):
        selected=torch.zeros_like(m['labels'],dtype=torch.bool);selected[m['rows']]=True
        ch=global_channels(r['gaussian_membership'][0,0],m['labels'],memory[t,:len(m['labels'])],c.id_slots,selected)
        records.append(record_from_frame(r,0,ch,c.children,c.ome_median_iterations))
    r0,r1=rows;v0=valid[0,:r0['object_tokens'].shape[2]];v1=valid[1,:r1['object_tokens'].shape[2]]
    # Queries are row-independent: skip zero-loss invalid rows, exactly preserving ID loss.
    return dict(unknown=r1['object_tokens'][0,0,v1].float(),history_features=r0['object_tokens'][0,0,v0].float(),
        history_ids=memory[0,:len(v0)][v0],current=records[1],records=records[:1],cm=r1['token_membership'][0,0,:,v1],ome=model.ome),target[1,:len(v1)][v1],gt[1,:len(v1)][v1],torch.ones_like(v1[v1])

def freeze_digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        if k.startswith('backbone.teacher.'):continue
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def main():
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl',timeout=datetime.timedelta(hours=8))
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    step=0;smoke='--smoke' in sys.argv;out=ROOT/('validation/smoke' if smoke else 'run');out.mkdir(parents=True,exist_ok=True);resume=out/'RESUME.json'
    try:
        assert not (out/'TRAIN_COMPLETE.json').exists(),'Refuse duplicate training'
        model=load();frozen_before=freeze_digest(model);heads=make_heads(model)
        assert all(not p.requires_grad for p in model.parameters())
        optimizers={v:torch.optim.AdamW([dict(params=[p for p in h.parameters() if p.requires_grad and (p.ndim>1)==decay],weight_decay=.05 if decay else 0) for decay in [True,False]],lr=1e-4,betas=(.9,.95),eps=1e-8,foreach=False) for v,h in heads.items()}
        protocol=json.loads((ROOT/'DATA_PROTOCOL.json').read_text());assert digest(protocol['manifest'])==protocol['sha256']
        dataset=SequenceDataset(protocol['manifest'],'train',ROOT/'runtime/data_cache');assert len(dataset)==8337
        sampler=DistributedSampler(dataset,num_replicas=world,rank=rank,seed=42,shuffle=True,drop_last=False);assert len(sampler)*4==4172
        epoch0=offset=0
        if resume.exists() and not smoke:
            receipt=json.loads(resume.read_text())
            ck=torch.load(out/f"resume_{receipt['generation']}_rank{rank}.pt",map_location='cpu',weights_only=False)
            assert ck['step']==receipt['step']
            for v in VARIANTS:heads[v].load_state_dict(ck['heads'][v]);optimizers[v].load_state_dict(ck['optimizers'][v])
            step=ck['step'];epoch0=ck['epoch'];offset=ck['offset'];random.setstate(ck['python']);np.random.set_state(ck['numpy']);torch.set_rng_state(ck['cpu']);torch.cuda.set_rng_state(ck['cuda'])
            del ck
        elif (out/'TRAIN_STARTED.json').exists() and not smoke:raise RuntimeError('Interrupted run has no committed recovery; inspect, do not silently restart')
        if rank==0 and not smoke:write(out/'TRAIN_STARTED.json',dict(status='STARTED',world=world,windows=8337,epochs=4,updates=4172,global_batch=8,variants=VARIANTS,initialization='89557 step4172 for ALL arms',identity_only=True,frozen_sha256=frozen_before,seed=42,resume_step=step))
        initial={v:{k:p.detach().clone() for k,p in h.named_parameters() if p.requires_grad} for v,h in heads.items()}
        tick=time.time()
        for epoch in range(epoch0,4):
            sampler.set_epoch(epoch)
            for pos,index in enumerate(sampler):
                if epoch==epoch0 and pos<offset:continue
                batch=move_batch(dataset[index],'cuda');args,target,gt,valid=extract(model,batch)
                if len(args['history_ids']) and len(args['unknown']):
                    old=args['records'][0];words=args['history_ids'].unique(sorted=True)
                    args['geometry_evidence']=heads['B2'].geometry(args['current'],old,args['cm'],old['channels'][:,words],model.ome)
                row={'step':step+1,'epoch':epoch,'position':pos,'index':int(index),'rank':rank,'valid':int(valid.sum())}
                for v,h in heads.items():
                    o=optimizers[v];o.zero_grad(set_to_none=True)
                    for group in o.param_groups:group['lr']=schedule(step,4172)['lr']
                    prediction=h.associate_scene(**args);loss=id_loss(h,prediction,target,gt,valid)
                    if not torch.isfinite(loss):raise FloatingPointError(v+' nonfinite loss')
                    loss.backward()
                    for p in h.parameters():
                        if p.requires_grad:
                            assert p.grad is not None
                            dist.all_reduce(p.grad);p.grad.div_(world)
                    norm=torch.nn.utils.clip_grad_norm_([p for p in h.parameters() if p.requires_grad],1.)
                    if not torch.isfinite(norm):raise FloatingPointError(v+' nonfinite gradient')
                    o.step();row[v]=dict(loss=float(loss),gradient_norm=float(norm))
                step+=1
                with (out/f'train_rank{rank}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                del batch,args,prediction,loss
                if smoke:
                    if step>=3:
                        changed={v:[k for k,p in h.named_parameters() if p.requires_grad and not torch.equal(p,initial[v][k])] for v,h in heads.items()}
                        assert all(changed.values())
                        assert freeze_digest(model)==frozen_before
                        write(ROOT/'validation'/f'GPU_TRAIN_rank{rank}.json',dict(passed=True,steps=step,changed=changed,frozen_unchanged=True,world=world,GPU=torch.cuda.get_device_name(),seconds=time.time()-tick))
                        dist.barrier();return
                if not smoke and (step%100==0 or step%len(sampler)==0):
                    next_epoch,next_pos=(epoch+1,0) if pos+1==len(sampler) else (epoch,pos+1)
                    state=dict(step=step,epoch=next_epoch,offset=next_pos,heads={v:h.state_dict() for v,h in heads.items()},optimizers={v:o.state_dict() for v,o in optimizers.items()},python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
                    # Two-generation commit: never overwrite the last committed recovery.
                    gen=step%200;dest=out/f'resume_{gen}_rank{rank}.pt';tmp=dest.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(dest)
                    dist.barrier()
                    if rank==0:write(resume,dict(step=step,generation=gen,world=world))
                    dist.barrier();del state
        assert step==4172 and freeze_digest(model)==frozen_before
        changes={v:[k for k,p in h.named_parameters() if p.requires_grad and not torch.equal(p,initial[v][k])] for v,h in heads.items()}
        assert all(any(k.startswith('projection.') for k in changed) for changed in changes.values())
        hashes={}
        for v,h in heads.items():
            sha=hashlib.sha256()
            for k,p in h.state_dict().items():sha.update(k.encode());sha.update(p.detach().cpu().contiguous().numpy().tobytes())
            hashes[v]=sha.hexdigest()
        write(out/f'TRAIN_COMPLETE_rank{rank}.json',dict(passed=True,updates=step,world=world,frozen_unchanged=True,frozen_sha256=frozen_before,seconds=time.time()-tick,changed_parameters=changes,head_state_hashes=hashes))
        dist.barrier()
        if rank==0:
            for r in range(world):assert json.loads((out/f'TRAIN_COMPLETE_rank{r}.json').read_text())['head_state_hashes']==hashes,'Rank head weights diverged'
            hashes={}
            for v,h in heads.items():
                dest=ROOT/'checkpoints'/f'{v}.pt';torch.save(dict(head=h.state_dict(),variant=v,step=step,config=model.c.to_dict()),dest);hashes[v]=digest(dest)
            assert all(json.loads((out/f'TRAIN_COMPLETE_rank{r}.json').read_text())['passed'] for r in range(world))
            write(out/'TRAIN_COMPLETE.json',dict(status='COMPLETED',updates=step,epochs=4,world=world,windows=8337,checkpoints=hashes,frozen_unchanged=True))
        dist.barrier()
    except Exception:
        write(out/f'FAILED_TRAIN_rank{rank}.json',dict(step=step,traceback=traceback.format_exc()));raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()
