"""Three-epoch RGB-render-only adaptation, then export a frozen metric Omega asset."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.runtime_bootstrap import prepare_runtime
prepare_runtime(ROOT)
import argparse,datetime,hashlib,json,math,os,random,time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.optim import ZeroRedundancyOptimizer
from scripts.verified_runtime_stage import load_run_config,sha
from scripts.scannet_data_snapshot import verify_job_snapshot
from scripts.train_dual_stream_v1 import cohorts,build_batch,write
from scripts.dual_stream_training_policy import epoch_order
from scripts.dual_stream_frozen_cache import cpu_tree,atomic_torch_save
from tokengs.models.instok_metric_omega import MetricOmega,PixelAlignedAdaptation,enable_checkpointing,OFFICIAL_SHA
from tokengs.options import config_defaults
from native_scannet.runtime import renderer

class Task(torch.nn.Module):
    def __init__(self,model,perceptual):super().__init__();self.model=model;self.perceptual=perceptual
    def forward(self,batch):return self.model(batch,self.perceptual)

def parameter_hash(model):
    h=hashlib.sha256()
    for n,p in model.named_parameters():h.update(n.encode());h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def important(model):
    names=dict(model.named_parameters());prefixes=['omega.aggregator.patch_embed.','omega.aggregator.frame_blocks.','omega.aggregator.inter_frame_blocks.','omega.camera_head.','omega.depth_head.proj.','omega.intrinsic_embed.','auxiliary.']
    return {prefix:[n for n,p in names.items() if p.requires_grad and n.startswith(prefix)] for prefix in prefixes}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-root',type=Path,required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();run=a.run_root;cfg=load_run_config(run);verify_job_snapshot(cfg)
    rank,local,world=(int(os.environ[n]) for n in ['RANK','LOCAL_RANK','WORLD_SIZE']);assert world==4
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=45));torch.cuda.set_device(local);device=torch.device('cuda',local)
    renderer();random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=run/('smoke' if a.smoke else 'train');assert not (out/f'STARTED_rank{rank:02d}.json').exists()
    if not a.smoke:
        gate=json.loads((run/'smoke/SMOKE_PASSED.json').read_text());assert gate['status']=='PASSED' and gate['code_sha']==cfg['code_sha'] and gate['world_size']==4 and gate['updates']==3
    if rank==0:assert sha(cfg['options']['vggt_checkpoint'])==OFFICIAL_SHA
    dist.barrier()
    omega=MetricOmega(cfg['options']['vggt_checkpoint']);enable_checkpointing(omega)
    opt=config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=4)
    model=PixelAlignedAdaptation(omega,opt).to(device)
    import lpips
    perceptual=lpips.LPIPS(net='vgg',verbose=False).to(device).eval().requires_grad_(False)
    ddp=DistributedDataParallel(Task(model,perceptual),device_ids=[local],broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True)
    names={n:p for n,p in model.named_parameters() if p.requires_grad};families=important(model);assert all(families.values())
    initial={key:hashlib.sha256(b''.join(names[n].detach().cpu().contiguous().numpy().tobytes() for n in ns)).hexdigest() for key,ns in families.items()}
    optimizer=ZeroRedundancyOptimizer([dict(params=[p for n,p in names.items() if n.startswith('omega.')],lr=1e-5,family='omega'),dict(params=[p for n,p in names.items() if not n.startswith('omega.')],lr=1e-4,family='auxiliary')],optimizer_class=torch.optim.AdamW,betas=(.9,.95),eps=1e-8,weight_decay=.05,foreach=False)
    meta=dict(code_sha=cfg['code_sha'],official_omega_sha256=OFFICIAL_SHA,epochs=3,updates=3129,global_batch=8,world_size=4,accumulation=2,Context_RGB_K_only=True,GT_pose_depth_generation=False,metric_units_per_meter=.15,depth_median_normalization=False,auxiliary_discarded_for_stageB=True,recipe=cfg['pre_adaptation'])
    write(out/f'STARTED_rank{rank:02d}.json',meta)
    frozen={n:p.detach().cpu().clone() for n,p in model.named_parameters() if not p.requires_grad}
    windows,_,_=cohorts();orders=[epoch_order(len(windows),e) for e in range(3)]
    from torch.utils.tensorboard import SummaryWriter
    writer=SummaryWriter(str(run/('smoke_tensorboard' if a.smoke else 'tensorboard'))) if rank==0 else None
    steps=[0,1391,3128] if a.smoke else range(3129);started=time.monotonic();log=(out/f'updates_rank{rank:02d}.jsonl').open('x')
    for number,step in enumerate(steps):
        tick=time.monotonic();ddp.train();perceptual.eval();optimizer.zero_grad(set_to_none=True)
        factor=min(1.,(step+1)/157)*(.1+.9*.5*(1+math.cos(math.pi*max(0,step-157)/max(1,3129-157))))
        for group in optimizer.param_groups:group['lr']=(1e-5 if group['family']=='omega' else 1e-4)*factor
        metrics=[];indices=[]
        for micro in range(2):
            index=orders[step//1043][(step%1043)*8+micro*world+rank];indices.append(index);batch=build_batch(opt,windows[index],device)
            loss,m,geometry=ddp(batch);assert torch.isfinite(loss);(loss/2).backward()
            metrics.append({k:float(v.detach()) for k,v in m.items()});del loss,m,geometry,batch
        if number==0 or number==len(steps)-1:
            gradients={key:sum(float(names[n].grad.float().square().sum()) for n in ns if names[n].grad is not None)**.5 for key,ns in families.items()}
            assert all(math.isfinite(v) and v>0 for v in gradients.values()),gradients
            write(out/f'GRADIENTS_{step+1}_rank{rank:02d}.json',dict(status='PASSED',norms=gradients))
        norm=torch.nn.utils.clip_grad_norm_(list(names.values()),.5);assert torch.isfinite(norm);optimizer.step()
        row=dict(update=step+1,epoch=step//1043,source_indices=indices,seconds=time.monotonic()-tick,gradient_norm=float(norm),**{k:sum(m[k] for m in metrics)/2 for k in metrics[0]})
        assert all(math.isfinite(v) for v in row.values() if isinstance(v,float));log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
        mean=torch.tensor([row[k] for k in ['psnr','psnr_context','psnr_novel','mse','lpips','median_depth_m']],device=device,dtype=torch.float64);dist.all_reduce(mean);mean/=world
        if writer:
            for key,value in zip(['psnr','psnr_context','psnr_novel','mse','lpips','median_depth_m'],mean.tolist()):writer.add_scalar('train/'+key,value,step+1)
            if (step+1)%10==0 or a.smoke:writer.flush();print(json.dumps(row),flush=True)
        if not a.smoke and (step+1)%1043==0:
            optimizer.consolidate_state_dict(to=0)
            if rank==0:atomic_torch_save(dict(model=cpu_tree(model.state_dict()),optimizer=optimizer.state_dict(),progress=dict(epoch=(step+1)//1043,full_updates=step+1),meta=meta),out/'checkpoint_latest.pt')
            dist.barrier()
    log.close()
    for n,p in model.named_parameters():
        if n in frozen:assert torch.equal(p.detach().cpu(),frozen[n]) and p.grad is None
    changed={key:hashlib.sha256(b''.join(names[n].detach().cpu().contiguous().numpy().tobytes() for n in ns)).hexdigest()!=initial[key] for key,ns in families.items()};assert all(changed.values())
    hashes=[None]*world;dist.all_gather_object(hashes,parameter_hash(model));assert len(set(hashes))==1
    write(out/f'UPDATE_AUDIT_rank{rank:02d}.json',dict(status='PASSED',updates=len(steps),DDP_replicas_equal=True,required_changed=changed,all_parameter_sha256=hashes[0],confidence_head_unchanged=True))
    if rank==0:
        data=dict(status='PASSED',updates=len(steps),world_size=4,global_batch=8,code_sha=cfg['code_sha'],smoke_weights_used_for_training=False,elapsed_seconds=time.monotonic()-started,depth_median_normalization=False)
        if not a.smoke:
            rolling=torch.load(out/'checkpoint_latest.pt',map_location='cpu',mmap=True,weights_only=False)
            assert rolling['progress']==dict(epoch=3,full_updates=3129)
            states=rolling['optimizer']['state'];assert states and all(int(st['step'])==3129 for st in states.values())
            assert all(torch.isfinite(t).all() for st in states.values() for t in st.values() if torch.is_tensor(t))
            target=out/'omega_adapted_final.pt';atomic_torch_save(dict(omega={n[len('omega.'):]:v for n,v in rolling['model'].items() if n.startswith('omega.')},meta=meta,optimizer_audit=dict(step=3129,finite=True)),target)
            check=torch.load(target,map_location='cpu',weights_only=False,mmap=True)
            assert all(torch.equal(v,rolling['model']['omega.'+n]) for n,v in check['omega'].items())
            data.update(checkpoint=str(target),checkpoint_sha256=sha(target),optimizer_step=3129,optimizer_finite=True,omega_parameters_frozen_in_stageB=True)
            del check,rolling
            (out/'checkpoint_latest.pt').unlink()
        write(out/('SMOKE_PASSED.json' if a.smoke else 'TRAINING_COMPLETE.json'),data)
        writer.close()
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
