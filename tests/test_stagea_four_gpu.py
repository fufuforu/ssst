"""Real four-rank Gloo gradient/Adam equivalence using the exact production helper."""
import ast,importlib.util,json,tempfile,unittest
from pathlib import Path
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from stagea_next.four_gpu import trainer,pilot_gate
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/stage_a_20261123_v1/A2/model_code/scripts'
spec=importlib.util.spec_from_file_location('actual_accumulation',BASE/'factorial_accumulation.py');acc=importlib.util.module_from_spec(spec);spec.loader.exec_module(acc)

class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.recon=nn.Linear(3,2);self.under=nn.Linear(3,2)
    def forward(self,batch,step,audit=True):
        x,y=batch;lr=(self.recon(x)-y).square().mean();lu=(self.under(x)-y*.5).square().mean()
        return lr+lu,dict(loss_recon=float(lr.detach()),loss_understanding=float(lu.detach())),lr,lu

def batch(i):
    x=torch.tensor([[i+1.,i%3-1.,1.]],dtype=torch.float64)/4
    y=torch.tensor([[i%2*1.,i%3*1.]],dtype=torch.float64)
    return x,y

def worker(rank,folder):
    torch.set_num_threads(1);dist.init_process_group('gloo',init_method='file://'+str(Path(folder)/'store'),rank=rank,world_size=4)
    torch.manual_seed(42);model=Toy().double();ddp=DDP(model,find_unused_parameters=True)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,betas=(.9,.95),eps=1e-8,weight_decay=.05)
    for step in range(3):
        opt.zero_grad(set_to_none=True);ids=acc.sample_indices(list(range(8)),0,rank,4,2)
        acc.accumulate(ddp,(batch(i) for i in ids),step,2)
        for module in [model.recon,model.under]:torch.nn.utils.clip_grad_norm_(module.parameters(),1.)
        opt.step()
    if rank==0:torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict()),Path(folder)/'distributed.pt')
    dist.barrier();dist.destroy_process_group()

class FourTests(unittest.TestCase):
    def test_actual_ddp_accumulation_matches_global_eight_adam(self):
        with tempfile.TemporaryDirectory() as folder:
            torch.multiprocessing.start_processes(worker,args=(folder,),nprocs=4,join=True,start_method='fork')
            actual=torch.load(Path(folder)/'distributed.pt',weights_only=False)
            torch.manual_seed(42);model=Toy().double();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,betas=(.9,.95),eps=1e-8,weight_decay=.05)
            for step in range(3):
                opt.zero_grad(set_to_none=True)
                sum(model(batch(i),step)[0] for i in range(8)).div(8).backward()
                for module in [model.recon,model.under]:torch.nn.utils.clip_grad_norm_(module.parameters(),1.)
                opt.step()
            for k,v in model.state_dict().items():torch.testing.assert_close(v,actual['model'][k],rtol=1e-10,atol=1e-12)
            for i,state in opt.state_dict()['state'].items():
                for k,v in state.items():torch.testing.assert_close(v,actual['optimizer']['state'][i][k],rtol=1e-10,atol=1e-12)
    def test_all_batches_and_epoch_order_are_preserved(self):
        ns={'torch':torch};tree=ast.parse((BASE/'dual_stream_training_policy.py').read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['CONFIG','RECIPE'] for t in n.targets) or isinstance(n,ast.FunctionDef) and n.name=='epoch_order']
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'production_epoch_order','exec'),ns)
        count=0
        for epoch in range(4):
            order=ns['epoch_order'](8337,epoch)
            for step in range(1043):
                old=order[step*8:(step+1)*8];new=[acc.sample_indices(order,step,rank,4,2)[micro] for micro in range(2) for rank in range(4)]
                self.assertEqual(old,new);count+=1
        self.assertEqual(count,4172)
    def test_world_sensitive_gates_and_loop_compile(self):
        text=(ROOT/'experiments/stage_a2_next_20261124_v1/anchor1024_fresh4/source/sprecon/train.py').read_text();fixed=trainer(text)
        self.assertIn('metrics=accumulate(ddp,batches,step,2',fixed);self.assertNotIn('loss.backward()',fixed)
        self.assertIn('hashes=[None]*world',fixed);self.assertIn("gate['world_size']==world",fixed)
        self.assertNotIn('world_size=8',fixed);self.assertNotIn('del loss,lr,lu,batch',fixed)
        gate=pilot_gate((ROOT/'stagea/pilot_gate.py').read_text());self.assertIn('ranks=4',gate)
        ast.parse(fixed);ast.parse(gate)
if __name__=='__main__':unittest.main()
