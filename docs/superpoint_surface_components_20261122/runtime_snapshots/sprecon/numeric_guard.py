"""Replay original B1 until its discarded-position overflow, prove, then repair/retry.

The optimizer never consumes nonfinite gradients. A different failure is fatal.
"""
from pathlib import Path
import json,random
import numpy as np
import torch
import torch.distributed as dist
from sprecon.numeric_head import install,witness


def write(path,data):
 path=Path(path);temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temporary.replace(path)


class NumericHeadGuard:
 def __init__(self,native,out,rank,require_reproduction=True,replay_root=None):
  self.native=native;self.out=Path(out);self.rank=rank;self.fixed=False;self.events=[];self.step=0;self.require_reproduction=require_reproduction
  self.replay={}
  if replay_root is not None and require_reproduction:
   self.replay={r['update']:r for r in (json.loads(line) for line in (Path(replay_root)/f'updates_rank{rank:02d}.jsonl').read_text().splitlines())}
   failure=json.loads((Path(replay_root)/f'GRADIENT_FAILURE_119_rank{rank:02d}.json').read_text());self.replay[119]=dict(update=119,source_index=failure['source_index'])
  self.handle=native.non_rgb_activation_head.register_forward_hook(self.observe)

 def begin(self,step,index):
  self.step=step;self.index=index;self.events=[]
  if self.require_reproduction and step+1 in self.replay:assert self.replay[step+1]['source_index']==index,'Replay data order mismatch'
  self.rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state())
  if self.require_reproduction and step>=256 and not self.fixed:raise RuntimeError('Original unused-position overflow not reproduced by update256; no unsupported repair or final conclusion')

 def observe(self,head,args,result):
  if self.fixed or not torch.is_grad_enabled():return
  bad=~torch.isfinite(result[...,:3])
  if bool(bad.any()):
   first=bad.nonzero()[0];parent=int(first[1])//64
   with torch.no_grad():raw=head.deconv(args[0]).reshape(*args[0].shape[:2],64,10)[:,parent:parent+1].detach().cpu()
   proof=witness(raw,head.scale_shift,head.scale_cap)
   evidence=dict(step=self.step+1,rank=self.rank,source_index=self.index,parent=parent,
     radius_native=float(self.native.anchor_seed['radius'][0,parent]),proof=proof)
   self.events.append(evidence)
   torch.save(dict(raw=raw,scale_shift=head.scale_shift,scale_cap=head.scale_cap,evidence=evidence),self.out/f'OVERFLOW_RAW_{self.step+1}_rank{self.rank:02d}.pt')
   write(self.out/f'OVERFLOW_{self.step+1}_rank{self.rank:02d}.json',evidence)

 def repair_and_retry(self,ddp,batch,step,previous_metrics,optimizer,clip_function):
  if self.fixed:raise FloatingPointError('Nonfinite gradients after numeric repair; refuse further workarounds')
  records=[None]*dist.get_world_size();dist.all_gather_object(records,self.events)
  found=[item for group in records for item in group]
  if not found:raise FloatingPointError('Nonfinite gradients without discarded-position overflow; root cause not confirmed')
  for item in found:
   p=item['proof']
   assert p['unused_absolute_position_inf']>0 and p['original_xyz_gradient_nan']>0
   assert p['active_forward_finite'] and p['active_forward_exactly_equal']
   assert p['original_shape_gradient_finite'] and p['repaired_gradient_finite'] and p['repaired_xyz_gradient_nonzero']
  install(self.native);self.fixed=True;optimizer.zero_grad(set_to_none=True)
  random.setstate(self.rng[0]);np.random.set_state(self.rng[1]);torch.set_rng_state(self.rng[2]);torch.cuda.set_rng_state(self.rng[3])
  loss,metrics,reconstruction,understanding=ddp(batch,step)
  differences={key:abs(metrics[key]-previous_metrics[key]) for key in ['loss','loss_recon','l1','ssim','visibility','chamfer','opacity','psnr']}
  tolerances={key:(.005 if key=='psnr' else .001 if key in ('loss','loss_recon','chamfer') else .0001) for key in differences}
  assert all(differences[key]<tolerances[key] for key in differences),differences
  loss.backward();norms=clip_function(optimizer)
  metrics.update({k:v for k,v in previous_metrics.items() if k not in metrics})
  metrics.update(numeric_repair_applied=1,discarded_position_overflow_confirmed=1)
  proof=dict(status='CONFIRMED_AND_REPAIRED',step=step+1,source_index=self.index,rank=self.rank,
    actual_overflow_events=found,forward_metric_max_abs_difference=differences,
    original_backward_nonfinite=True,repaired_backward_finite=True,optimizer_step_before_repair=False,
    forward_metric_tolerances=tolerances,same_data_order_verified_through=min(step+1,119),
    unchanged='raw a+r*delta, native scale/rotation, SH1, RGB losses, learning rate, samples, RNG and budgets')
  write(self.out/f'NUMERIC_REPAIR_rank{self.rank:02d}.json',proof)
  if self.rank==0:write(self.out/'NUMERIC_REPAIR_CONFIRMED.json',proof)
  return loss,metrics,reconstruction,understanding,norms
