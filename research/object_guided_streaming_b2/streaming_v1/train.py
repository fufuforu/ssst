# SPDX-License-Identifier: Apache-2.0
"""One joint model, full four-step BPTT; validation and formal use same loop."""
import argparse
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler
from .config import Config
from .data import SequenceDataset,move_batch
from .factory import build_a2,SHA
from .losses import sequence_loss
from .sampling import GlobalBatchSampler
from .logging_utils import ScalarMean,write_scalars
from .checkpointing import restore_training


def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(p)


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--config',type=Path);p.add_argument('--steps',type=int,default=0)
    p.add_argument('--epochs',type=int,default=4);p.add_argument('--accumulation',type=int,default=1)
    p.add_argument('--resume',type=Path);p.add_argument('--require-validation',type=Path)
    p.add_argument('--workers',type=int,default=0);p.add_argument('--no-lpips',action='store_true')
    p.add_argument('--tensorboard',type=Path,default=None)
    a=p.parse_args();rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    if a.require_validation:
        receipt=json.loads(a.require_validation.read_text())
        if receipt.get('status')!='PASSED' or receipt.get('optimizer_steps',0)<100:
            raise RuntimeError('Formal training requires 100 stable joint GPU updates')
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'STARTED.json').exists() and not a.resume:raise ValueError('Do not replay existing training attempt')
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl')
    random.seed(42+rank);np.random.seed(42+rank);torch.manual_seed(42+rank);torch.cuda.manual_seed_all(42+rank)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=Config(**json.loads(a.config.read_text())) if a.config else Config()
    model=build_a2(cfg,device,report_path=a.output/f'WEIGHT_TRANSFER_rank{rank}.json')
    dataset=SequenceDataset(a.manifest,'train',a.cache)
    if not len(dataset):raise RuntimeError('No training windows')
    # Use the same deterministic epoch sampler on one and many ranks. A fresh
    # RandomSampler after resume would otherwise reorder the remaining windows.
    sampler=GlobalBatchSampler(dataset,world,rank,a.accumulation)
    loader=DataLoader(dataset,batch_size=None,sampler=sampler,num_workers=a.workers)
    names={n:p for n,p in model.named_parameters() if p.requires_grad}
    parameters=list(names.values());optimizer=torch.optim.AdamW(parameters,lr=1e-4,betas=(.9,.95),weight_decay=.05)
    perceptual=None
    if not a.no_lpips:
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).to(device).eval().requires_grad_(False)
    update=0;start_epoch=0;resume_batch=0
    if a.resume:
        update,start_epoch,resume_batch=restore_training(
            a.resume,model,optimizer,cfg.to_dict(),SHA,rank,world)
    task=DDP(model,device_ids=[local],find_unused_parameters=True,broadcast_buffers=False) if world>1 else model
    model.train();optimizer.zero_grad(set_to_none=True)
    start=time.perf_counter();log=(a.output/f'updates_rank{rank}.jsonl').open('a' if a.resume else 'x')
    writer=None
    if rank==0 and a.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(a.tensorboard),flush_secs=15,max_queue=20,purge_step=update+1 if a.resume else None)
        writer.add_text('run/config',json.dumps(cfg.to_dict(),indent=2),update)
        writer.add_text('run/hardware',f'world_size={world}, accumulation={a.accumulation}, global_batch={world*a.accumulation}',update)
        writer.flush()
    if rank==0:write(a.output/'STARTED.json',dict(config=cfg.to_dict(),world_size=world,accumulation=a.accumulation,
        manifest=str(a.manifest),samples_per_epoch=len(dataset),batches_per_rank=len(loader),
        optimizer_steps_per_epoch=(len(loader)+a.accumulation-1)//a.accumulation,
        baseline_sha256=SHA,mode='joint_short_validation' if a.steps else 'joint_formal',
        full_BPTT=True,LPIPS_enabled=not a.no_lpips,GT_pose_generation=False,
        tensorboard=str(a.tensorboard) if a.tensorboard else None,global_batch=world*a.accumulation,
        sampler_padding_per_epoch=sampler.total-len(dataset)))
    module_gradient_seen=set();peak=0;last=time.perf_counter()
    try:
        for epoch in range(start_epoch,a.epochs if not a.steps else max(a.epochs,100)):
            if sampler:sampler.set_epoch(epoch)
            micro_metrics=ScalarMean();update_start=time.perf_counter()
            for index,sample in enumerate(loader):
                if epoch==start_epoch and index<resume_batch:continue
                data_seconds=time.perf_counter()-last
                batch=move_batch(sample,device)
                torch.cuda.reset_peak_memory_stats(device);torch.cuda.synchronize();forward_start=time.perf_counter()
                profiling=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) if update==0 and rank==0 else nullcontext()
                with profiling as profiler:
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        outputs,state=task(batch['inputs']['images'][None],batch['inputs']['intrinsics'][None])
                if profiler is not None:
                    profiler.export_chrome_trace(str(a.output/'first_sequence_trace.json'))
                    events=profiler.key_averages()
                    (a.output/'component_profile.txt').write_text(events.table(sort_by='self_cpu_time_total',row_limit=60))
                    write(a.output/'component_profile.json',[dict(name=e.key,cpu_time_total_us=e.cpu_time_total,
                        device_time_total_us=getattr(e,'device_time_total',0),calls=e.count) for e in events
                        if e.key in ('single_frame_encoder','recurrent_frame_scene','full_scene_gaussian_decode',
                                     'renderer_weighted_semantic_memory','objects_association_birth_membership')])
                # Pinned gsplat and renderer transpose run in their original fp32 path.
                loss,metrics=sequence_loss(model,outputs,batch,perceptual)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite joint loss')
                torch.cuda.synchronize();forward_seconds=time.perf_counter()-forward_start
                backward_start=time.perf_counter();(loss/a.accumulation).backward();torch.cuda.synchronize()
                backward_seconds=time.perf_counter()-backward_start
                micro_metrics.add(dict(metrics,timing=dict(data_seconds=data_seconds,
                    forward_loss_render_seconds=forward_seconds,backward_seconds=backward_seconds)))
                peak=max(peak,torch.cuda.max_memory_allocated())
                if (index+1)%a.accumulation==0 or index+1==len(loader):
                    norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
                    gradients={}
                    for family in ('recurrent','camera_head','depth_adapter','anchor_update','candidate','decoder',
                                   'understanding.semantic_update','understanding.object_update','understanding.affinity',
                                   'understanding.birth','understanding.mask_head','understanding.identity'):
                        # A2 mask_head is the same module as encoder.semantic.
                        # mask_embedder. named_parameters removes aliases, so
                        # prefix matching can silently find no parameters.
                        family_parameters={id(p):p for p in model.get_submodule(family).parameters() if p.requires_grad}
                        if not family_parameters:raise RuntimeError('Monitored trainable module has no parameters: '+family)
                        squared=sum(float(p.grad.float().square().sum()) for p in family_parameters.values() if p.grad is not None)
                        gradients[family]=squared**.5
                        if squared>0:module_gradient_seen.add(family)
                    optimizer.step();optimizer.zero_grad(set_to_none=True);update+=1
                    peak=max(peak,torch.cuda.max_memory_allocated())
                    # Mean all microbatches, then all ranks; rank0-only logging
                    # must not present its last microbatch as the global loss.
                    global_metrics=micro_metrics.mean()
                    global_metrics.update({'gradients/'+key:value for key,value in gradients.items()})
                    global_metrics.update(gradient_norm=float(norm),epoch_fraction=epoch+(index+1)/len(loader),
                        optimizer_lr=optimizer.param_groups[0]['lr'],
                        optimizer_update_seconds=time.perf_counter()-update_start)
                    if world>1:
                        keys=sorted(global_metrics)
                        values=torch.tensor([global_metrics[key] for key in keys],device=device,dtype=torch.float64)
                        dist.all_reduce(values);values/=world
                        global_metrics=dict(zip(keys,values.cpu().tolist()))
                    peak_value=torch.tensor(float(peak),device=device,dtype=torch.float64)
                    if world>1:dist.all_reduce(peak_value,op=dist.ReduceOp.MAX)
                    global_metrics['peak_gpu_GiB']=float(peak_value)/(1024**3)
                    for view_count in range(1,5):
                        for scope in ('context','target'):
                            source=f'step{view_count}/psnr_{scope}'
                            global_metrics[f'PSNR/{scope}/{view_count}view']=global_metrics[source]
                    if writer:write_scalars(writer,global_metrics,update)
                    micro_metrics=ScalarMean();update_start=time.perf_counter()
                    metrics.update(update=update,epoch=epoch,batch=index,gradient_norm=float(norm),gradients=gradients,
                        peak_gpu_bytes=peak,data_seconds=data_seconds,forward_loss_render_seconds=forward_seconds,
                        backward_seconds=backward_seconds,elapsed_seconds=time.perf_counter()-start,
                        encoder_calls=model.encoder.calls,global_scalar_means=global_metrics)
                    log.write(json.dumps(metrics,allow_nan=False)+'\n');log.flush();print(json.dumps(metrics),flush=True)
                    if update%25==0 or a.steps and update>=a.steps or index+1==len(loader):
                        rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                                 python=random.getstate(),numpy=np.random.get_state())
                        rng_by_rank=[None]*world
                        if world>1:dist.all_gather_object(rng_by_rank,rng)
                        else:rng_by_rank[0]=rng
                        # Trainable model and optimizer checkpoint; frozen assets remain
                        # immutable references with SHA identities. Full model state is
                        # saved for strict restoration, no partial-load assumptions.
                        if rank==0:
                            path=a.output/'checkpoint_latest.pt';temp=path.with_suffix('.partial')
                            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),config=cfg.to_dict(),
                                baseline_sha256=SHA,updates=update,epoch=epoch,next_batch=index+1,
                                world_size=world,rng_by_rank=rng_by_rank),temp);temp.replace(path)
                    if a.steps and update>=a.steps:break
                del outputs,state,loss,batch;last=time.perf_counter()
            resume_batch=0
            if a.steps and update>=a.steps:break
        required={'recurrent','camera_head','depth_adapter','anchor_update','candidate','decoder',
                  'understanding.semantic_update','understanding.object_update','understanding.affinity',
                  'understanding.birth','understanding.mask_head','understanding.identity'}
        missing=sorted(required-module_gradient_seen)
        if missing:raise RuntimeError('No observed nonzero gradient in required modules: '+str(missing))
        if rank==0:write(a.output/'COMPLETE.json',dict(status='PASSED',optimizer_steps=update,epochs=a.epochs,
            elapsed_seconds=time.perf_counter()-start,peak_gpu_bytes=peak,world_size=world,
            gradient_families=sorted(module_gradient_seen),config=cfg.to_dict(),full_BPTT=True))
    except Exception:
        import traceback
        write(a.output/f'FAILED_rank{rank}.json',dict(status='FAILED',updates=update,traceback=traceback.format_exc()))
        raise
    finally:
        if writer:writer.close()
        log.close()
        if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
