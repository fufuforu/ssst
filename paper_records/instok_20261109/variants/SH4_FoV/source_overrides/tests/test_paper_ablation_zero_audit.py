from pathlib import Path
import sys,tempfile,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.optim import ZeroRedundancyOptimizer
from scripts.paper_ablation_final_storage import audit_optimizer_local

def worker(rank,store,result):
 torch.set_num_threads(1);dist.init_process_group('gloo',init_method='file://'+store,rank=rank,world_size=4)
 torch.manual_seed(42);model=nn.Sequential(*[nn.Linear(4,4) for _ in range(4)])
 ddp=nn.parallel.DistributedDataParallel(model)
 optimizer=ZeroRedundancyOptimizer([dict(params=list(model.parameters()),family='reconstruction')],optimizer_class=torch.optim.AdamW,lr=.001)
 for step in range(3):
  optimizer.zero_grad();ddp(torch.ones(2,4)*(rank+1)).square().mean().backward();optimizer.step()
 local=audit_optimizer_local(optimizer,3);proof=[None]*4;dist.all_gather_object(proof,local)
 assert all(x['finite'] and x['reconstruction_steps']==3 and not x['optimizer_consolidated'] for x in proof)
 if rank==0:Path(result).write_text(json.dumps(dict(status='PASSED',ranks=4,updates=3,local_audits=proof,no_state_consolidation=True))+'\n')
 dist.destroy_process_group()
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as t:
  result=str(Path(t)/'result.json');mp.spawn(worker,args=(str(Path(t)/'store'),result),nprocs=4,join=True)
  print(Path(result).read_text())
