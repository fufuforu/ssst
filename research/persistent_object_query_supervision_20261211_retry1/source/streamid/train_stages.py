"""Two-stage causal experiment, resumable ZeRO-1 AdamW on eight GPUs."""
import argparse,datetime,hashlib,json,os,random,time,traceback,gc
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.utils.data.distributed import DistributedSampler
from .formal_train import average_gradients,aggregate,write
from .config import Config
from .backbone import FrozenStreamVGGT
from .adaptation import TrainableStreamVGGT,PixelAdaptation
from .model import Model
from .rendering import Renderer
from .runtime import prepare_renderer
from .data import SequenceDataset,move_batch,sha
from .training import step
from .recipe import parameter_groups
from .evaluation import evaluate
from .logging import Logger


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())


def restore_rng(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['cpu']);torch.cuda.set_rng_state(r['cuda'])


def save_checkpoint(run,model,optimizer,current,budget,epoch,offset,rank,world,stage,config,source_sha):
    optimizer.consolidate_state_dict(to=0)
    states=[None]*world if rank==0 else None
    dist.gather_object(rng_state(),states,dst=0)
    if rank==0:
        state=model.state_dict()
        if stage=='joint':state={k:v for k,v in state.items() if not k.startswith('backbone.')}
        value=dict(model={k:v.detach().cpu() for k,v in state.items()},optimizer=optimizer.state_dict(),step=current,budget=budget,epoch=epoch,offset=offset,stage=stage,config=config,rng_per_rank=states,source_backbone_sha256=source_sha)
        tmp=run/'checkpoint_latest.pt.tmp';torch.save(value,tmp);tmp.replace(run/'checkpoint_latest.pt')
        write(run/'CHECKPOINT.json',dict(step=current,epoch=epoch,offset=offset,budget=budget,stage=stage))
        del value
    dist.barrier()


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['adapt','joint'],required=True);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl',timeout=datetime.timedelta(hours=4))
    run=a.root/('stage1_adapt' if a.stage=='adapt' else 'stage2_joint');run.mkdir(exist_ok=True);logger=None;current=0
    try:
        if (run/'COMPLETE.json').exists():raise RuntimeError('Stage already complete; refuse duplicate training')
        protocol=json.loads((a.root/'DATA_PROTOCOL.json').read_text());assert sha(protocol['manifest'])==protocol['sha256']
        train=SequenceDataset(protocol['manifest'],'train',a.root/'data_snapshot');val=SequenceDataset(protocol['manifest'],'val',a.root/'data_snapshot')
        sampler=DistributedSampler(train,num_replicas=world,rank=rank,shuffle=True,seed=42,drop_last=False)
        epochs=3 if a.stage=='adapt' else 4;budget=len(sampler)*epochs
        torch.manual_seed(42);np.random.seed(42);random.seed(42)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        c=Config();prepare_renderer()
        if a.stage=='adapt':
            official=json.loads((a.root/'OFFICIAL_WEIGHTS.json').read_text());source_sha=official['sha256']
            backbone=TrainableStreamVGGT(official['path'],source_sha,size=c.backbone_size,point_source=c.geometry_source).cuda()
            model=PixelAdaptation(backbone,Renderer(c.image_size)).cuda()
            groups=[dict(params=[p for p in model.parameters() if p.requires_grad],weight_decay=.05)]
            base_lr=1e-5
        else:
            receipt=json.loads((a.root/'stage1_adapt/COMPLETE.json').read_text());assert receipt['status']=='COMPLETED' and receipt['step']==3129
            adapted=receipt['backbone'];source_sha=receipt['backbone_sha256']
            backbone=FrozenStreamVGGT(adapted,source_sha,size=c.backbone_size,point_source=c.geometry_source).cuda()
            model=Model(c,backbone,Renderer(c.image_size)).cuda();groups=parameter_groups(model);base_lr=c.learning_rate
        parameters=[p for p in model.parameters() if p.requires_grad]
        optimizer=ZeroRedundancyOptimizer(groups,optimizer_class=torch.optim.AdamW,lr=base_lr,betas=(.9,.95),eps=1e-8,foreach=False)
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().requires_grad_(False).eval()
        start_epoch=offset=0;checkpoint=run/'checkpoint_latest.pt'
        if checkpoint.exists():
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
            assert saved['stage']==a.stage and saved['budget']==budget and saved['source_backbone_sha256']==source_sha and saved['config']==c.to_dict()
            if a.stage=='adapt':model.load_state_dict(saved['model'],strict=True)
            else:
                incompatible=model.load_state_dict(saved['model'],strict=False)
                assert not incompatible.unexpected_keys and all(k.startswith('backbone.') for k in incompatible.missing_keys)
                assert len(incompatible.missing_keys)==len(backbone.state_dict())
            optimizer.load_state_dict(saved['optimizer']);current=saved['step'];start_epoch=saved['epoch'];offset=saved['offset'];restore_rng(saved['rng_per_rank'][rank]);del saved
        if rank==0:
            write(run/'STARTED.json',dict(stage=a.stage,world_size=world,epochs=epochs,budget=budget,train_windows=len(train),val_windows=len(val),global_batch=world,padding_per_epoch=len(sampler)*world-len(train),context=2,novel=2,config=c.to_dict(),source_backbone_sha256=source_sha,backbone_frozen=a.stage=='joint',resume_step=current,adapt_learning_rate=base_lr if a.stage=='adapt' else None))
            logger=Logger(run)
        model.train();tick=time.time()
        for epoch in range(start_epoch,epochs):
            sampler.set_epoch(epoch)
            for pos,index in enumerate(sampler):
                if epoch==start_epoch and pos<offset:continue
                batch=move_batch(train[index],'cuda')
                if a.stage=='adapt':
                    optimizer.zero_grad(set_to_none=True);loss,row,g=model(batch,perceptual)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite adaptation loss')
                    loss.backward();average_gradients(parameters,world)
                    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in parameters):raise FloatingPointError('Nonfinite adaptation gradient')
                    norm=torch.nn.utils.clip_grad_norm_(parameters,1.);optimizer.step();row['grad_norm']=float(norm)
                    del loss,g
                else:row,details=step(model,batch,optimizer,perceptual,gradient_sync=lambda:average_gradients(parameters,world),update_index=current,total_updates=budget);del details
                current+=1
                if current<=2:write(run/f'GPU_STEP_{current}_rank{rank}.json',dict(passed=True,formal_update=current,metrics=row,peak_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name()))
                merged=aggregate(row)
                if rank==0:logger.add(current,dict(merged,epoch=epoch+1,elapsed_seconds=time.time()-tick))
                del batch,row
                if current%250==0 or pos+1==len(sampler):
                    next_epoch,next_offset=(epoch+1,0) if pos+1==len(sampler) else (epoch,pos+1)
                    save_checkpoint(run,model,optimizer,current,budget,next_epoch,next_offset,rank,world,a.stage,c.to_dict(),source_sha)
        optimizer.zero_grad(set_to_none=True);gc.collect();dist.barrier()
        if a.stage=='adapt':
            if rank==0:
                out=run/'backbone_adapted.pt';tmp=out.with_suffix('.pt.tmp')
                torch.save(dict(model={k:v.detach().cpu() for k,v in model.backbone.state_dict().items()}),tmp);tmp.replace(out)
                # Constructor accepts precisely the official state schema, so the
                # next stage can assert strict loading and independently hash it.
                digest=sha(out);write(run/'COMPLETE.json',dict(status='COMPLETED',stage=a.stage,step=current,budget=budget,backbone=str(out),backbone_sha256=digest,validation='downstream frozen-backbone training and independent validation'))
        else:
            sums={};counts={};num=0;model.eval()
            with (run/f'validation_rank{rank}.jsonl').open('w') as log:
                for index in range(rank,len(val),world):
                    batch=move_batch(val[index],'cuda');metrics=evaluate(model,batch,perceptual,run/'visuals'/f'val{index}' if index<8 else None)
                    log.write(json.dumps(dict(index=index,scene=val.records[index]['scene'],metrics=metrics))+'\n');log.flush()
                    for k,v in metrics.items():
                        if v is not None:sums[k]=sums.get(k,0.)+v;counts[k]=counts.get(k,0)+1
                    num+=1;del batch,metrics
            values=[None]*world if rank==0 else None;dist.gather_object(dict(sums=sums,counts=counts,clips=num),values,dst=0)
            if rank==0:
                assert sum(v['clips'] for v in values)==len(val)
                keys=set().union(*(v['sums'] for v in values));means={k:sum(v['sums'].get(k,0.) for v in values)/sum(v['counts'].get(k,0) for v in values) for k in keys}
                write(run/'VALIDATION.json',dict(clips=len(val),mean=means,aggregation='clip mean diagnostic; separate from fixed All6 protocol'))
                write(run/'COMPLETE.json',dict(status='COMPLETED',stage=a.stage,step=current,budget=budget,checkpoint=str(checkpoint),backbone_sha256=source_sha,validation=str(run/'VALIDATION.json')))
    except Exception:
        write(run/f'FAILED_rank{rank}.json',dict(step=current,traceback=traceback.format_exc()));raise
    finally:
        if logger:logger.close()
        if dist.is_initialized():dist.destroy_process_group()

if __name__=='__main__':main()
