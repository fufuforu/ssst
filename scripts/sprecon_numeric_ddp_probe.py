"""Actual two-process CPU DDP validation of same-batch retry after NaN all-reduce."""
import json,math,os
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from sprecon.numeric_head import anchored_from_raw,legacy_from_raw


class Probe(nn.Module):
 def __init__(self):
  super().__init__();self.head=nn.Linear(2048,640);self.fixed=False
  with torch.no_grad():
   self.head.weight.zero_();self.head.bias.zero_();self.head.bias.view(64,10)[:,6]=1;self.head.bias.view(64,10)[7,:3]=100
 def forward(self,tokens):
  raw=self.head(tokens).reshape(1,1,64,10);mu=torch.zeros(1,1,3);radius=torch.full((1,1),.01)
  if self.fixed:output=anchored_from_raw(raw,mu,radius,1-math.log(.075),.075)
  else:
   unused=legacy_from_raw(self.head(tokens).reshape(1,1,64,10),1-math.log(.075),.075)
   output=torch.cat(((mu[:,:,None]+radius[:,:,None,None]*raw[...,:3]).flatten(1,2),unused[...,3:]),-1)
  return output.sum()


dist.init_process_group('gloo');torch.set_num_threads(1)
model=Probe();ddp=DistributedDataParallel(model,find_unused_parameters=True,gradient_as_bucket_view=True)
optimizer=torch.optim.SGD(model.parameters(),lr=.001);tokens=torch.zeros(1,1,2048)
original=ddp(tokens);assert torch.isfinite(original);original.backward()
assert torch.isnan(model.head.weight.grad).sum()==6144 and torch.isnan(model.head.bias.grad).sum()==3
optimizer.zero_grad(set_to_none=True);model.fixed=True
repaired=ddp(tokens);assert torch.equal(original.detach(),repaired.detach());repaired.backward()
assert all(torch.isfinite(p.grad).all() for p in model.parameters())
torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
assert all(torch.isfinite(p).all() for p in model.parameters())
print(json.dumps(dict(status='PASSED',rank=dist.get_rank(),world_size=dist.get_world_size(),original_nan_weight_elements=6144,original_nan_bias_elements=3,same_batch_forward_equal=True,retried_DDP_backward_finite=True,optimizer_steps=1)),flush=True)
dist.barrier();dist.destroy_process_group()
