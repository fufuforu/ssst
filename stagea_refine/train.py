"""Train only a new one-step refiner; source A2 reconstruction/understanding stay frozen."""
import argparse,contextlib,datetime,hashlib,json,math,os,time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from stagea_refine.common import *
from stagea_refine.runtime import setup,load_base,make_refiner,inputs,clear

def model_sha(model):
 h=hashlib.sha256()
 for n,p in model.state_dict().items():h.update(n.encode());h.update(p.detach().contiguous().cpu().numpy().tobytes())
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',required=True,choices=['R1','R2']);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();cfg=read(RUN/'configuration.json');arm=RUN/a.arm;out=arm/('smoke' if a.smoke else 'refiner_train')
 rank,local,world=[int(os.environ[n]) for n in ['RANK','LOCAL_RANK','WORLD_SIZE']];assert world==4
 torch.cuda.set_device(local);device=torch.device('cuda',local);dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30));torch.set_num_threads(4)
 if rank==0:out.mkdir(exist_ok=False)
 dist.barrier()
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 if rank==0:assert sha(CHECKPOINT)==CHECKPOINT_SHA
 dist.barrier();opt=setup(4);base=load_base(opt,device);refiner=make_refiner(a.arm=='R2',device)
 from scripts.native_joint4_support import FrozenStateAudit
 frozen=FrozenStateAudit(base);write(out/f'FROZEN_INITIAL_rank{rank:02d}.json',frozen.after_ddp())
 if a.smoke:
  from stagea_refine.preflight import gpu
  write(out/f'P0_BASELINE_REPLAY_rank{rank:02d}.json',gpu(base,refiner,opt,device,rank))
 initial=model_sha(refiner);ddp=DDP(refiner,device_ids=[local],broadcast_buffers=False)
 from scripts.train_dual_stream_v1 import cohorts,build_batch
 from scripts.dual_stream_training_policy import epoch_order
 from native_scannet.core import ssim_loss,visibility
 import lpips
 perceptual=lpips.LPIPS(net='vgg',verbose=False).to(device).eval().requires_grad_(False)
 windows,_,_=cohorts();order=epoch_order(len(windows),4);assert len(order)==8344
 groups=[dict(params=[p for p in refiner.parameters() if p.ndim>=2],weight_decay=.05),dict(params=[p for p in refiner.parameters() if p.ndim<2],weight_decay=0.)]
 adam=torch.optim.AdamW(groups,lr=1e-4,betas=(.9,.95),eps=1e-8)
 if not a.smoke:
  gate=read(arm/'smoke/COMPLETE.json');assert gate['status']=='PASSED' and gate['initial_sha256']==initial and gate['updates']==2
 limit=2 if a.smoke else 1043;write(out/f'STARTED_rank{rank:02d}.json',dict(arm=a.arm,source_sha256=CHECKPOINT_SHA,initial_sha256=initial,trainable_parameters=sum(p.numel() for p in refiner.parameters()),updates=limit,world_size=4,accumulation=2,base_trainable=0))
 from torch.utils.tensorboard import SummaryWriter
 writer=SummaryWriter(str(arm/('smoke_tensorboard' if a.smoke else 'tensorboard'))) if rank==0 else None
 log=(out/f'updates_rank{rank:02d}.jsonl').open('x');started=time.monotonic();proof=None
 for step in range(limit):
  tick=time.monotonic();adam.zero_grad(set_to_none=True);lr=1e-4*min(1.,(step+1)/100)
  for group in adam.param_groups:group['lr']=lr
  records=[]
  for micro in range(2):
   index=order[step*8+micro*world+rank];batch=build_batch(opt,windows[index],device);pred,args=inputs(base,batch['images_input'],batch['intrinsics_all'][:,:2])
   with ddp.no_sync() if micro==0 else contextlib.nullcontext():
    g,stats=ddp(*args)
    if step==0 and micro==0:assert torch.equal(g,args[0]),'Zero-head initialization changed GS'
    r=base.metric_gs.render(g,batch['cam_view_all'],g.new_zeros(3),batch['intrinsics_all']);image=r['images_pred'].clamp(0,1);truth=batch['images_all'];l1=(image-truth).abs().mean();ssim=ssim_loss(image.flatten(0,1),truth.flatten(0,1));lp=perceptual(image.flatten(0,1)*2-1,truth.flatten(0,1)*2-1).mean();vis=visibility(g[0,:,:3],dict(cam_view=batch['cam_view_all'],intrinsics=batch['intrinsics_all']),near=.015)
    loss=l1+.2*ssim+.05*lp+vis;assert torch.isfinite(loss);(loss/2).backward()
   mse=(image.detach()-truth).square().flatten(2).mean(-1);records.append(dict(source_index=index,loss=float(loss.detach()),l1=float(l1.detach()),ssim=float(ssim.detach()),lpips=float(lp.detach()),visibility=float(vis.detach()),psnr=float((-10*mse.clamp_min(1e-12).log10()).mean()),**{k:float(v) for k,v in stats.items()}))
   if a.smoke and step==1 and micro==1:
    with torch.no_grad():
     old=refiner.understanding;refiner.understanding=not old;counter,_=refiner(*args);refiner.understanding=old
     effect=float((counter-g.detach()).abs().max());assert (effect>0) if a.arm=='R2' else True
     proof=dict(status='PASSED',semantic_counterfactual_max_gs_difference=effect,semantic_rms=records[-1]['semantic_rms'],zero_initial_identity=True,observed_fraction=records[-1]['visible_fraction'])
     assert proof['observed_fraction']>0 and (proof['semantic_rms']>0 if a.arm=='R2' else proof['semantic_rms']==0)
   clear(base);del pred,args,g,r,image,truth,loss,batch
  norm=float(torch.nn.utils.clip_grad_norm_(refiner.parameters(),1.,error_if_nonfinite=True));adam.step();frozen.verify_step()
  assert all(p.grad is None for p in base.parameters())
  metrics=dict(update=step+1,seconds=time.monotonic()-tick,lr=lr,gradient_norm=norm,peak_allocated_bytes=torch.cuda.max_memory_allocated(),microbatches=records)
  log.write(json.dumps(metrics,allow_nan=False)+'\n');log.flush()
  if writer:
   for key in ['loss','psnr','visible_fraction','semantic_rms','xyz_update_m','color_update','opacity_update']:writer.add_scalar('train/'+key,float(np.mean([r[key] for r in records])),step+1)
  if rank==0 and (a.smoke or (step+1)%10==0):print(json.dumps(metrics),flush=True)
  if rank==0 and not a.smoke and ((step+1)%250==0 or step+1==limit):
   tmp=out/'checkpoint_latest.tmp';torch.save(dict(refiner={k:v.detach().cpu() for k,v in refiner.state_dict().items()},optimizer=adam.state_dict(),updates=step+1,initial_sha256=initial,source_checkpoint_sha256=CHECKPOINT_SHA,understanding=refiner.understanding,configuration=cfg),tmp);tmp.replace(out/'checkpoint_latest.pt')
 log.close();endpoint=model_sha(refiner);allhash=[None]*world;dist.all_gather_object(allhash,endpoint);assert len(set(allhash))==1 and endpoint!=initial
 write(out/f'FROZEN_ENDPOINT_rank{rank:02d}.json',frozen.finish());write(out/f'UPDATE_AUDIT_rank{rank:02d}.json',dict(status='PASSED',updates=limit,initial_sha256=initial,endpoint_sha256=endpoint,DDP_replicas_equal=True,base_parameter_updates=0,semantic_probe=proof))
 dist.barrier()
 if rank==0:
  if not a.smoke:
   saved=torch.load(out/'checkpoint_latest.pt',map_location='cpu',weights_only=False);assert all(int(v['step'])==1043 for v in saved['optimizer']['state'].values());assert all(torch.isfinite(v).all() for s in saved['optimizer']['state'].values() for v in s.values() if torch.is_tensor(v))
   saved.pop('optimizer');torch.save(saved,out/'checkpoint_final.pt')
  write(out/'COMPLETE.json',dict(status='PASSED',updates=limit,initial_sha256=initial,endpoint_sha256=endpoint,world_size=4,global_batch=8,base_parameter_updates=0,seconds=time.monotonic()-started,refine_steps=1,smoke_weights_reused=False))
 if writer:writer.close()
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
