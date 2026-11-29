import argparse,datetime,json,os,time,traceback
from collections import defaultdict
from pathlib import Path
import torch
from .source_location import install as install_source_location
install_source_location()
import torch.distributed as dist
from torch.utils.data import DataLoader,Subset
from .config import Config
from .factory import build
from .data import Dataset,move_batch
from .losses import sequence_loss
from .training import parameter_groups,learning_rate,average_gradients,aggregate_scalars
from .checkpoint import save,restore,rng_state,restore_rng
from .evaluate import evaluate
from .run_policy import checkpoint_due as should_checkpoint,validation_due
from streaming_v1.sampling import GlobalBatchSampler


def write(path,value):
    path=Path(path);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def main():
    import faulthandler
    faulthandler.enable()
    faulthandler.dump_traceback_later(180,repeat=True)
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--config',required=True,type=Path);p.add_argument('--resume',type=Path)
    p.add_argument('--short-steps',type=int,default=0);p.add_argument('--short-samples',type=int,default=8)
    p.add_argument('--require-preflight',type=Path);p.add_argument('--require-short',type=Path)
    p.add_argument('--tensorboard',type=Path,required=True)
    p.add_argument('--final-checkpoint-only',action='store_true')
    p.add_argument('--final-validation-only',action='store_true')
    p.add_argument('--skip-short-quality-gate',action='store_true',help='Train full budget without short-run quality admission; GPU preflight remains required')
    p.add_argument('--allow-baseline-loss-change',action='store_true')
    a=p.parse_args();c=Config(**json.loads(a.config.read_text()))
    if not a.short_steps:
        receipt=json.loads(a.require_preflight.read_text()) if a.require_preflight else {}
        if receipt.get('status')!='PASSED' or receipt.get('version')!='object_query_propagation_v3':
            raise RuntimeError('V3 requires its own passed real-data GPU preflight receipt')
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    if c.global_batch%world:raise ValueError('Global batch must divide rank count')
    accumulation=c.global_batch//world
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl',timeout=datetime.timedelta(hours=24))
    a.output.mkdir(exist_ok=True,parents=True)
    if (a.output/'STARTED.json').exists() and not a.resume:raise RuntimeError('Refuse to replay existing experiment')
    model=build(c,device,a.output/f'INITIALIZATION_rank{rank}.json')
    faulthandler.cancel_dump_traceback_later()
    if rank==0:
        print(json.dumps(dict(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                              frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                              initialization_report=str(a.output/'INITIALIZATION_rank0.json'))),flush=True)
    groups,description=parameter_groups(model,c)
    if rank==0:write(a.output/'OPTIMIZER_GROUPS.json',dict(algorithm='AdamW',betas=[.9,.95],eps=1e-8,
                                  parameters=description,gradient_sync='bucketed full-parameter mean; unused local gradients contribute zero'))
    parameters=[p for p in model.parameters() if p.requires_grad]
    if world>1:
        from torch.distributed.optim import ZeroRedundancyOptimizer
        optimizer=ZeroRedundancyOptimizer(groups,optimizer_class=torch.optim.AdamW,lr=c.learning_rate,betas=(.9,.95),eps=1e-8)
    else:optimizer=torch.optim.AdamW(groups,lr=c.learning_rate,betas=(.9,.95),eps=1e-8)
    import lpips
    perceptual=lpips.LPIPS(net='vgg',verbose=False).to(device).eval().requires_grad_(False)
    dataset=Dataset(a.manifest,'train',a.cache,c);validation=Dataset(a.manifest,'val',a.cache,c)
    short_indices=[]
    if a.short_steps:
        short_indices=torch.linspace(0,len(dataset)-1,min(a.short_samples,len(dataset))).long().tolist()
        dataset=Subset(dataset,short_indices)
    sampler=GlobalBatchSampler(dataset,world,rank,accumulation)
    loader=DataLoader(dataset,batch_size=None,sampler=sampler,num_workers=0)
    per_epoch=len(loader)//accumulation;total=a.short_steps or per_epoch*c.epochs
    # Short training exercises the actual formal LR/loss timescale, rather than
    # accelerating all schedules into a tiny artificial run.
    schedule_total=((len(Dataset(a.manifest,'train',a.cache,c))+c.global_batch-1)//c.global_batch)*c.epochs
    update=0;start_epoch=0;resume_batch=0
    if a.resume:update,start_epoch,resume_batch=restore(a.resume,model,optimizer,rank,world,c,
                                         allow_baseline_loss_change=a.allow_baseline_loss_change)
    writer=None
    if rank==0:
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(a.tensorboard),purge_step=update+1 if a.resume else None,flush_secs=15)
        writer.add_text('protocol/config',json.dumps(c.to_dict(),indent=2),update);writer.flush()
        write(a.output/'STARTED.json',dict(config=c.to_dict(),world_size=world,accumulation=accumulation,
              global_batch=c.global_batch,samples=len(dataset),steps_per_epoch=per_epoch,total_budget=total,
              formal_schedule_budget=schedule_total,object_supervision="TALA_newborn_only",
              short_sample_indices=short_indices,
              full_BPTT=True,decoder_fresh_trainable=True,
              short_quality_gate_waived=a.skip_short_quality_gate,
              final_checkpoint_only=a.final_checkpoint_only,final_validation_only=a.final_validation_only,
              dynamic_tokens_no_truncation=True,tensorboard=str(a.tensorboard),resume=str(a.resume) if a.resume else None))
    log=(a.output/f'updates_rank{rank}.jsonl').open('a' if a.resume else 'x')
    model.train();optimizer.zero_grad(set_to_none=True)
    start=time.perf_counter();gradient_seen=set();admission_records=[];psnr_records=[]
    families=['decoder.blocks','decoder.color_blocks','decoder.non_rgb','decoder.color_head','recurrent',
              'camera_head','depth_adapter','understanding.detection',
              'understanding.object_decoder','understanding.birth','understanding.visible','understanding.semantic_update']
    try:
        for epoch in range(start_epoch,c.epochs if not a.short_steps else 10000):
            sampler.set_epoch(epoch);means=defaultdict(list);iteration=time.perf_counter()
            for index,sample in enumerate(loader):
                if epoch==start_epoch and index<resume_batch:continue
                data_start=time.perf_counter();batch=move_batch(sample,device);data_seconds=time.perf_counter()-data_start
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    outputs,state=model(batch['inputs']['images'][None],batch['inputs']['intrinsics'][None],update=update)
                forward_memory=torch.cuda.memory_allocated()
                loss,metrics=sequence_loss(model,outputs,batch,perceptual,update,schedule_total,
                                            diagnostic=update%c.diagnostics_interval==0)
                metrics['system/memory_after_model_forward']=forward_memory
                metrics['system/memory_after_loss_forward']=torch.cuda.memory_allocated()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite joint loss')
                (loss/accumulation).backward()
                metrics['system/memory_after_backward']=torch.cuda.memory_allocated()
                for key,value in metrics.items():means[key].append(value)
                means['system/data_time'].append(data_seconds)
                if (index+1)%accumulation==0:
                    average_gradients(parameters,world)
                    norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
                    from .training import family_gradient_norms
                    for family,norm_value in family_gradient_norms(model,families).items():
                        if norm_value>0:gradient_seen.add(family)
                        means['gradient/'+family].append(norm_value)
                    lr=learning_rate(update,schedule_total,c)
                    for group in optimizer.param_groups:group['lr']=lr
                    optimizer.step();optimizer.zero_grad(set_to_none=True);update+=1
                    means['optim/learning_rate'].append(lr);means['optim/grad_norm'].append(float(norm))
                    means['system/gpu_memory_allocated'].append(torch.cuda.memory_allocated())
                    means['system/gpu_memory_peak'].append(torch.cuda.max_memory_allocated())
                    means['system/iteration_time'].append(time.perf_counter()-iteration)
                    global_metrics=aggregate_scalars(means,device,world)
                    if writer:
                        for key,value in global_metrics.items():writer.add_scalar(key,value,update)
                        # SummaryWriter flushes asynchronously every 15 seconds.
                    row=dict(update=update,epoch=epoch,batch=index,metrics=global_metrics)
                    log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
                    if rank==0:print(json.dumps(row),flush=True)
                    admission_records.append(global_metrics.get('admission/step4/acceptance_ratio'))
                    psnr_records.append(global_metrics.get('train/step4/recon/current_psnr'))
                    means=defaultdict(list);iteration=time.perf_counter()
                del outputs,state,loss,batch
                if (index+1)%accumulation==0:
                    checkpoint_due=should_checkpoint(update,total,index+1==len(loader),bool(a.short_steps),a.final_checkpoint_only)
                    if checkpoint_due:
                        save(a.output/'checkpoint_latest.pt',model,optimizer,update,epoch,index+1,rank,world,c)
                    quick_due,epoch_due=validation_due(update,total,index+1==len(loader),bool(a.short_steps),a.final_validation_only,c.quick_val_interval)
                    if quick_due or epoch_due:
                        if world>1:dist.barrier()
                        if rank==0:
                            rng=rng_state()
                            try:
                                evaluate(model,validation,perceptual,writer,update,a.output/f'validation_step{update}.json',
                                         limit=0 if epoch_due else c.quick_val_windows,prefix='val' if epoch_due else 'val_subset')
                            finally:restore_rng(rng)
                        if world>1:dist.barrier()
                    if a.short_steps and update>=a.short_steps:break
            resume_batch=0
            if a.short_steps and update>=a.short_steps:break
        if rank==0:
            missing=sorted(set(['decoder.blocks','decoder.color_blocks','decoder.non_rgb','decoder.color_head','recurrent','camera_head','depth_adapter','understanding.object_decoder','understanding.semantic_update'])-gradient_seen)
            ratios=[v for v in admission_records if v is not None]
            receipt=dict(status='PASSED' if not missing else 'FAILED',optimizer_steps=update,epochs=c.epochs,
                         world_size=world,elapsed_seconds=time.perf_counter()-start,gradient_families=sorted(gradient_seen),
                         missing_gradients=missing,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                         acceptance_ratios=ratios,psnr_current=psnr_records)
            receipt['quality_gate']='disabled: engineering validation only'
            write(a.output/'COMPLETE.json',receipt)
            if receipt['status']!='PASSED':raise RuntimeError('Engineering gradient validation failed: '+json.dumps(receipt))
    except Exception:
        write(a.output/f'FAILED_rank{rank}.json',dict(update=update,traceback=traceback.format_exc()))
        raise
    finally:
        log.close()
        if writer:writer.close()
        if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
