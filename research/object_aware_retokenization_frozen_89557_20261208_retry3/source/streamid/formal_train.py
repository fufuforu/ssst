"""Fresh full-data eight-GPU training: replicated AdamW, original loss path."""
import argparse,datetime,gc,hashlib,json,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.utils.data.distributed import DistributedSampler
from .config import Config
from .backbone import FrozenStreamVGGT,anchor_projection_diagnostic
from .model import Model
from .rendering import Renderer
from .runtime import prepare_renderer
from .data import SequenceDataset,move_batch
from .training import step
from .evaluation import evaluate
from .logging import Logger


def write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def average_gradients(parameters,world):
    present=torch.tensor([p.grad is not None for p in parameters],device=parameters[0].device,dtype=torch.int32)
    dist.all_reduce(present,op=dist.ReduceOp.MAX)
    # Ordinary replicated gradient averaging. No optimizer/state sharding.
    for p,used in zip(parameters,present.tolist()):
        if not used:continue
        if p.grad is None:p.grad=torch.zeros_like(p)
        dist.all_reduce(p.grad);p.grad.div_(world)


def aggregate(row):
    # Optional per-sample diagnostics and no-match branches may emit different
    # fields. Establish one ordered union BEFORE reducing numeric tensors.
    schemas=[None]*dist.get_world_size()
    dist.all_gather_object(schemas,sorted(row))
    keys=sorted(set().union(*schemas))
    device='cuda' if dist.get_backend()=='nccl' else 'cpu'
    values=torch.tensor([[float(row[k]) if row.get(k) is not None else 0.,float(row.get(k) is not None)] for k in keys],device=device,dtype=torch.float64)
    dist.all_reduce(values)
    return {k:float(v[0]/v[1]) if v[1]>0 else None for k,v in zip(keys,values)}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--experiment-root',dest='root',type=Path,required=True)
    parser.add_argument('--output-dir',dest='run',type=Path,required=True)
    a=parser.parse_args();rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE'])
    if world!=8:raise ValueError('Exactly eight GPUs required')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl',timeout=datetime.timedelta(hours=4));logger=None;current=0
    a.run.mkdir(parents=True,exist_ok=True)
    try:
        protocol=json.loads((a.root/'DATA_PROTOCOL.json').read_text())
        assert hashlib.sha256(Path(protocol['manifest']).read_bytes()).hexdigest()==protocol['sha256']
        cache='/space/mawb/object_guided_streaming_b2_20261126/data_cache'
        dataset=SequenceDataset(protocol['manifest'],'train',cache)
        validation=SequenceDataset(protocol['manifest'],'val',cache)
        sampler=DistributedSampler(dataset,num_replicas=world,rank=rank,shuffle=True,seed=42,drop_last=False)
        budget=len(sampler)*4
        if rank==0:
            if (a.run/'STARTED.json').exists():raise RuntimeError('Refuse duplicate run')
            write(a.run/'STARTED.json',dict(formal_training=True,world_size=world,epochs=4,train_clips=len(dataset),
                val_clips=len(validation),global_batch=8,updates_per_epoch=len(sampler),formal_updates=budget,
                initialization='fresh task modules; frozen official pretrained StreamVGGT',final_step=budget,
                optimizer='ZeRO-1 sharded AdamW state; full parameters and averaged gradients',memory_optimizations_added=True,
                geometry_source='depth_unprojected',isolate_understanding=True,
                checkpoint_policy='final only',validation_policy='full val once after final checkpoint',
                padding_per_epoch=len(sampler)*world-len(dataset)))
            logger=Logger(a.run)
        dist.barrier()
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.manual_seed(42);np.random.seed(42);random.seed(42)
        c=Config()
        verified=json.loads((a.root/'weights/VERIFIED.json').read_text())
        pinned=json.loads(Path(__file__).with_name('WEIGHT_SOURCE.json').read_text())
        assert verified['sha256']==pinned['file']['lfs']['sha256']
        prepare_renderer()
        backbone=FrozenStreamVGGT(verified['path'],verified['sha256'],size=c.backbone_size,point_source=c.geometry_source).cuda()
        torch.manual_seed(42)
        model=Model(c,backbone,Renderer(c.image_size)).cuda()
        parameters=[p for p in model.parameters() if p.requires_grad]
        optimizer=ZeroRedundancyOptimizer(parameters,optimizer_class=torch.optim.AdamW,
            lr=c.learning_rate,betas=(.9,.95),eps=1e-8,weight_decay=c.weight_decay,foreach=False)
        assert not optimizer.optim.state
        write(a.run/f'INITIALIZATION_rank{rank}.json',dict(passed=True,task_weights='random seed42',optimizer_entries=0,
            pretrained_backbone_sha256=verified['sha256'],task_checkpoint_loaded=False,full_optimizer_replica=False,optimizer_state_sharded=True,
            allocated_bytes=torch.cuda.memory_allocated(),gpu=torch.cuda.get_device_name()))
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().requires_grad_(False).eval()
        record=json.loads((a.root/'FAILED_SAMPLE.json').read_text())
        regression_index=record['index']
        assert dataset.records[regression_index]==record['record']
        regression_batch=move_batch(dataset[regression_index],'cuda')
        rng_before=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state())
        model.eval()
        with torch.no_grad():
            regression_row,regression_details=step(model,regression_batch,None,perceptual,update=False)
        new_scale=float(regression_details['gauge']['scale'])
        old_signed=float(regression_details['gauge']['legacy_signed_ls_scale'])
        assert new_scale>0 and np.isfinite(new_scale) and np.isfinite(regression_row['loss/total'])
        write(a.run/f'CAMERA_FIX_GPU_REGRESSION_rank{rank}.json',dict(passed=True,scene=record['record']['scene'],
            dataset_index=regression_index,old_signed_ls_scale=old_signed,new_scale=new_scale,
            legacy_rule_would_fail=old_signed<=0,finite_full_joint_forward=True,
            full_context_and_novel_render=True,metrics=regression_row))
        projection=anchor_projection_diagnostic(regression_details['result']['geometry'],regression_details['result']['anchors'],regression_details['result']['anchor_source'],c.image_size)
        assert projection['max_error_pixels']<.01 and projection['positive_depth_fraction']==1.,str(projection)
        write(a.run/f'DEPTH_GEOMETRY_GPU_rank{rank}.json',dict(passed=True,**projection))
        del regression_batch,regression_details,regression_row
        model.reset();random.setstate(rng_before[0]);np.random.set_state(rng_before[1])
        torch.set_rng_state(rng_before[2]);torch.cuda.set_rng_state(rng_before[3]);del rng_before
        dist.barrier()
        model.train()
        for epoch in range(4):
            sampler.set_epoch(epoch)
            for index in sampler:
                batch=move_batch(dataset[index],'cuda')
                row,details=step(model,batch,optimizer,perceptual,
                    gradient_sync=lambda:average_gradients(parameters,world))
                current+=1
                if current==1:
                    write(a.run/f'FIRST_OPTIMIZER_STEP_rank{rank}.json',dict(passed=True,step=current,
                        full_forward_backward_adamw=True,metrics=row))
                if current==2:
                    write(a.run/f'SECOND_OPTIMIZER_STEP_rank{rank}.json',dict(passed=True,step=current,
                        full_forward_backward_adamw=True,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
                merged=aggregate(row)
                peak=torch.tensor(torch.cuda.max_memory_allocated(),device='cuda',dtype=torch.int64)
                dist.all_reduce(peak,op=dist.ReduceOp.MAX);merged['runtime/peak_gpu_memory_max_rank']=int(peak)
                if rank==0:logger.add(current,dict(merged,**{'train/epoch':epoch+1,'train/formal_update':current}))
                del batch,details,row
        optimizer.zero_grad(set_to_none=True);gc.collect();dist.barrier()
        optimizer.consolidate_state_dict(to=0)
        rng=dict(python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=[torch.cuda.get_rng_state()])
        all_rng=[None]*world if rank==0 else None;dist.gather_object(rng,all_rng,dst=0)
        if rank==0:
            checkpoint=dict(model={k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith('backbone.')},
                optimizer=optimizer.state_dict(),step=current,formal_updates=budget,formal_epochs=4,config=c.to_dict(),
                backbone_sha256=model.backbone.weight_sha256,stage='formal_full_dataset',rng_per_rank=all_rng,**rng)
            tmp=a.run/'checkpoint_latest.pt.tmp';torch.save(checkpoint,tmp);tmp.replace(a.run/'checkpoint_latest.pt');del checkpoint
            write(a.run/'TRAINING_COMPLETE.json',dict(status='COMPLETED',steps=current,formal_updates=budget,epochs=4,
                checkpoint=str(a.run/'checkpoint_latest.pt'),validation='pending'))
        dist.barrier()
        # No padding/duplication in evaluation. Each clip uses real streaming IDs.
        with (a.run/f'validation_rank{rank}.jsonl').open('x') as log:
            sums={};counts={};num=0
            for index in range(rank,len(validation),world):
                batch=move_batch(validation[index],'cuda')
                metrics=evaluate(model,batch,perceptual,a.run/'visuals'/f'val{index}' if index<8 else None)
                log.write(json.dumps(dict(index=index,scene=validation.records[index]['scene'],metrics=metrics))+'\n');log.flush()
                for key,value in metrics.items():
                    if value is not None:sums[key]=sums.get(key,0.)+value;counts[key]=counts.get(key,0)+1
                num+=1;del batch,metrics
        rows=[None]*world if rank==0 else None
        dist.gather_object(dict(sums=sums,counts=counts,clips=num),rows,dst=0)
        if rank==0:
            assert sum(r['clips'] for r in rows)==len(validation)
            keys=set().union(*(r['sums'] for r in rows))
            means={k:sum(r['sums'].get(k,0) for r in rows)/sum(r['counts'].get(k,0) for r in rows) for k in keys}
            write(a.run/'VALIDATION.json',dict(stage='full_independent_validation',clips=len(validation),
                aggregation='arithmetic clip means under current metric implementation; not pooled official ScanNet evaluator',
                predicted_ids_primary=True,oracle_diagnostic_only=True,mean=means))
            logger.add(current,{'val/'+k:v for k,v in means.items()})
            write(a.run/'COMPLETE.json',dict(status='COMPLETED',epochs=4,formal_updates=budget,step=current,
                checkpoint=str(a.run/'checkpoint_latest.pt'),validation=str(a.run/'VALIDATION.json')))
    except Exception as error:
        write(a.run/f'FAILED_rank{rank}.json',dict(step=current,epoch=locals().get('epoch'),
            dataset_index=locals().get('index'),sample_metadata=locals().get('batch',{}).get('metadata'),
            camera_diagnostic=getattr(error,'camera_diagnostic',None),traceback=traceback.format_exc()))
        raise
    finally:
        if logger:logger.close()
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':main()
