import copy,json,os,random,socket,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.optim import ZeroRedundancyOptimizer
from jobio.resume import restore,restore_rng
from jobio.transform import no_tensorboard,wide_resume,protocol
from jobio.publish import copy_verified

ROOT=Path(__file__).resolve().parents[1]

def test_transforms_preserve_budget_and_remove_tb():
    wide=ROOT/'experiments/stage_a2_anchor1024_a6000_node15_20261124_v2'
    text=wide_resume((wide/'source/sprecon/train.py').read_text())
    assert 'from torch.utils.tensorboard' not in text and 'writer=SummaryWriter' not in text
    assert 'range(start_update,limit)' in text and 'else 4172' in text
    assert 'restore(model,adam,restored,cfg,rank,world,task_state)' in text
    r=no_tensorboard((ROOT/'experiments/RCGG_4096x16_KNN8_T025_4ep_v2/source/sprecon/train.py').read_text())
    assert 'SummaryWriter' not in r
    q=protocol((wide/'siu3r_protocol/siu3r_protocol.py').read_text())
    assert 'SummaryWriter' not in q and 'TRAINPY=sys.executable' in q

def test_atomic_publication_and_failed_readback(tmp_path,monkeypatch):
    import jobio.publish as pub
    source=tmp_path/'local';dest=tmp_path/'shared';source.write_bytes(b'new checkpoint');dest.write_bytes(b'old checkpoint')
    real=pub.sha;monkeypatch.setattr(pub,'sha',lambda p:'broken')
    with pytest.raises(OSError):pub.copy_verified(source,dest)
    assert dest.read_bytes()==b'old checkpoint' and source.read_bytes()==b'new checkpoint'
    monkeypatch.setattr(pub,'sha',real);receipt=copy_verified(source,dest)
    assert dest.read_bytes()==source.read_bytes() and receipt['sha256']==real(dest)


def _worker(rank,port,output):
    torch.set_num_threads(1);dist.init_process_group('gloo',init_method='tcp://127.0.0.1:'+str(port),rank=rank,world_size=4)
    cfg=dict(resume_step=3,manifest_sha256='data',heldout_sha256='val',camera_protocol='same',required_budget_native_options={'num_gs_tokens':4096,'num_gaussians_per_token':16})
    def build():
        torch.manual_seed(42)
        model=torch.nn.Sequential(torch.nn.Linear(5,5),torch.nn.Dropout(.2),torch.nn.Linear(5,1)).double()
        model.config=SimpleNamespace(to_dict=lambda:{'width':5});model.frozen_omega=SimpleNamespace(source_identity={'frozen':'same'});model.sam_proposals=SimpleNamespace(source_identity={'sam':'same'})
        optimizer=ZeroRedundancyOptimizer([dict(params=list(model.parameters()),parameter_names=list(dict(model.named_parameters())))],optimizer_class=torch.optim.AdamW,lr=.01,betas=(.9,.95),foreach=False)
        return model,optimizer
    def update(ddp,opt,step):
        opt.zero_grad(set_to_none=True)
        for _ in range(2):
            x=torch.randn(2,5,dtype=torch.float64)+np.random.rand()+random.random()
            (ddp(x).square().mean()/2).backward()
        torch.nn.utils.clip_grad_norm_(ddp.module.parameters(),1.)
        for group in opt.param_groups:group['lr']=.01*(1-step/10)
        opt.step()
    m,opt=build();ddp=DistributedDataParallel(m)
    random.seed(123+rank);np.random.seed(123+rank);torch.manual_seed(123+rank)
    saved=None
    for step in range(6):
        update(ddp,opt,step)
        if step==2:
            rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.empty(0,dtype=torch.uint8))
            rngs=[None]*4;dist.all_gather_object(rngs,rng);opt.consolidate_state_dict(to=0)
            obj=[copy.deepcopy(opt.state_dict()) if rank==0 else None];dist.broadcast_object_list(obj,src=0)
            saved=dict(model=copy.deepcopy(m.state_dict()),optimizer=obj[0],rng_by_rank=rngs,progress=dict(epoch=0,update_in_epoch=3,full_updates=3),meta=dict(cfg,world_size=4,gradient_accumulation_steps=2,config=m.config.to_dict(),omega_identity=m.frozen_omega.source_identity,sam_identity=m.sam_proposals.source_identity))
    expected=copy.deepcopy(m.state_dict());rng_end=torch.get_rng_state();opt.consolidate_state_dict(to=0)
    opt_end=copy.deepcopy(opt.state_dict()) if rank==0 else None
    del ddp,opt,m
    new,adam=build();rng=restore(new,adam,saved,cfg,rank,4,lambda model:model.state_dict());wrapped=DistributedDataParallel(new)
    restore_rng(rng,cuda=False)
    for step in range(3,6):update(wrapped,adam,step)
    assert all(torch.equal(v,new.state_dict()[k]) for k,v in expected.items())
    assert torch.equal(rng_end,torch.get_rng_state())
    adam.consolidate_state_dict(to=0)
    if rank==0:
        after=adam.state_dict()
        assert after['param_groups']==opt_end['param_groups']
        for i,state in opt_end['state'].items():
            
            for k,v in state.items():
                if k=='step':assert torch.equal(v,after['state'][i][k])
                else:torch.testing.assert_close(v,after['state'][i][k],rtol=1e-14,atol=1e-16)
        Path(output).write_text(json.dumps(dict(status='PASSED',world_size=4,accumulation=2,model_bitwise_equal=True,adam_steps_equal=True,adam_moments_rtol=1e-14,adam_moments_atol=1e-16,rng_equal=True)))
    dist.destroy_process_group()

def test_four_rank_exact_optimizer_rng_resume(tmp_path):
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    output=tmp_path/'proof.json';mp.spawn(_worker,args=(port,str(output)),nprocs=4,join=True)
    assert json.loads(output.read_text())['status']=='PASSED'
