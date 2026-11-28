import socket
import unittest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from b2.training import average_gradients,parameter_groups,learning_rate,aggregate_scalars
from b2.config import Config


def worker(rank,port):
    dist.init_process_group('gloo',init_method=f'tcp://127.0.0.1:{port}',rank=rank,world_size=2)
    try:
        shared=torch.nn.Parameter(torch.ones(3));local=torch.nn.Parameter(torch.ones(2));unused=torch.nn.Parameter(torch.ones(1))
        shared.grad=torch.ones_like(shared)*(rank+1)
        if rank==0:local.grad=torch.ones_like(local)*4
        average_gradients([shared,local,unused],2,bucket_elements=4)
        torch.testing.assert_close(shared.grad,torch.full_like(shared,1.5))
        torch.testing.assert_close(local.grad,torch.full_like(local,2.))
        assert unused.grad is None
        accum={'common':[float(rank+1)]}
        if rank==0:accum['only_valid_novel']=[7.]
        result=aggregate_scalars(accum,'cpu',2)
        assert result['common']==1.5 and result['only_valid_novel']==7.
        from torch.distributed.optim import ZeroRedundancyOptimizer
        optimizer=ZeroRedundancyOptimizer([shared,local,unused],optimizer_class=torch.optim.AdamW,lr=.001,betas=(.9,.95))
        optimizer.step()
        values=[None,None];dist.all_gather_object(values,[shared.tolist(),local.tolist(),unused.tolist()])
        assert values[0]==values[1]
        assert unused.item()==1.,'Globally unused parameter must not decay'
        assert shared[0].item()<1 and local[0].item()<1
    finally:dist.destroy_process_group()


class Training(unittest.TestCase):
    def test_different_rank_graphs_and_missing_metrics(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        mp.start_processes(worker,args=(port,),nprocs=2,start_method='fork',join=True)

    def test_adamw_groups_and_a2_style_schedule(self):
        model=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.LayerNorm(4));c=Config()
        groups,description=parameter_groups(model,c)
        decay={id(p) for p in groups[0]['params']};no_decay={id(p) for p in groups[1]['params']}
        self.assertIn(id(model[0].weight),decay)
        self.assertIn(id(model[0].bias),no_decay)
        self.assertIn(id(model[1].weight),no_decay)
        self.assertLess(learning_rate(0,1584,c),c.learning_rate)
        self.assertAlmostEqual(learning_rate(1584,1584,c),c.learning_rate*c.lr_floor)


if __name__=='__main__':unittest.main()
