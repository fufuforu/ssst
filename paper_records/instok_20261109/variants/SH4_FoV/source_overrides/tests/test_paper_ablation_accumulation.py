"""Actual four-rank Gloo DDP accumulation vs the same ordered8-sample Adam update."""
from pathlib import Path
import sys,tempfile,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
from scripts.factorial_accumulation import accumulate,sample_indices
class Task(nn.Module):
 def __init__(self):
  super().__init__();self.w=nn.Parameter(torch.tensor([.4,-.3],dtype=torch.float64))
 def forward(self,batch,step,audit=True):
  loss=((self.w*batch[0]).sum()-batch[1]).square()
  return loss,{'loss':float(loss.detach())},loss,loss*0

def worker(rank,store,result):
 torch.set_num_threads(1);dist.init_process_group('gloo',init_method='file://'+store,rank=rank,world_size=4)
 model=Task();ddp=nn.parallel.DistributedDataParallel(model)
 optimizer=torch.optim.AdamW(model.parameters(),lr=.01,betas=(.9,.95),weight_decay=.05)
 ref=Task();refopt=torch.optim.AdamW(ref.parameters(),lr=.01,betas=(.9,.95),weight_decay=.05)
 for step in range(3):
  data=[(torch.tensor([i+1.,(i%3)-1.],dtype=torch.float64),torch.tensor(i*.2-.4,dtype=torch.float64)) for i in range(8)]
  order=list(range(8));ids=sample_indices(order,0,rank,4,2)
  optimizer.zero_grad();metrics=accumulate(ddp,(data[i] for i in ids),step,2)
  refopt.zero_grad();loss=sum(ref(d,step)[0] for d in data)/8;loss.backward()
  torch.testing.assert_close(model.w.grad,ref.w.grad,atol=1e-12,rtol=1e-12)
  optimizer.step();refopt.step();torch.testing.assert_close(model.w,ref.w,atol=1e-12,rtol=1e-12)
 if rank==0:Path(result).write_text(json.dumps(dict(status='PASSED',ranks=4,accumulation=2,global_batch=8,Adam_updates=3,reference_gradients_and_parameters_equal=True))+'\n')
 dist.destroy_process_group()
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as td:
  result=str(Path(td)/'result.json');mp.spawn(worker,args=(str(Path(td)/'store'),result),nprocs=4,join=True)
  print(Path(result).read_text(),flush=True)
