import ast,copy,tempfile
from pathlib import Path
import torch,torch.distributed as dist,torch.multiprocessing as mp
from torch.distributed.optim import ZeroRedundancyOptimizer
root=Path(__file__).parent
tree=ast.parse((root/'source/streamid/formal_train.py').read_text())
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='average_gradients')
ns={'torch':torch,'dist':dist};exec(compile(ast.Module(body=[fn],type_ignores=[]),'actual_gradient_sync','exec'),ns)
def worker(rank,path):
 dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2)
 torch.manual_seed(42);ref=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Linear(4,2))
 model=copy.deepcopy(ref)
 opt=torch.optim.AdamW(ref.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=.05,foreach=False)
 zero=ZeroRedundancyOptimizer(model.parameters(),optimizer_class=torch.optim.AdamW,lr=1e-4,betas=(.9,.95),weight_decay=.05,foreach=False)
 for step in range(3):
  opt.zero_grad(set_to_none=True);zero.zero_grad(set_to_none=True)
  # Distinct rank gradients and one locally missing parameter, matching production reduction.
  for i,p in enumerate(model.parameters()):p.grad=None if i==0 and rank==0 else torch.full_like(p,float(rank+step+1))
  ns['average_gradients'](list(model.parameters()),2)
  for i,p in enumerate(ref.parameters()):p.grad=torch.full_like(p,(step+2)/2 if i==0 else step+1.5)
  torch.nn.utils.clip_grad_norm_(ref.parameters(),1.,error_if_nonfinite=True)
  torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
  opt.step();zero.step()
  for a,b in zip(ref.parameters(),model.parameters()):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
 zero.consolidate_state_dict(to=0)
 if rank==0:
  saved=zero.state_dict()
  for i,s in opt.state_dict()['state'].items():
   for k in ('step','exp_avg','exp_avg_sq'):torch.testing.assert_close(s[k],saved['state'][i][k])
  # Consolidated checkpoint restores a normal AdamW without losing optimizer state.
  restored=torch.optim.AdamW(model.parameters());restored.load_state_dict(saved)
  assert all(float(s['step'])==3 for s in restored.state.values())
 dist.destroy_process_group()
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as tmp:mp.start_processes(worker,args=(str(Path(tmp)/'gloo'),),nprocs=2,start_method='fork',join=True)
 print('PASS: three real distributed ZeRO-1 updates equal full AdamW, clipping/locally-unused gradients, consolidated moments and restore')
