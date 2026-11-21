import copy
import pytest
import torch
from sprecon.allocation import allocate,apportion
from sprecon.model import LocalCenters


@pytest.mark.parametrize('sizes',[[2048],[1,4000,2],[4,6,90],[1]*1100,[2,1],[1]])
def test_budget_and_provenance(sizes):
    torch.manual_seed(13)
    labels=torch.arange(len(sizes)).repeat_interleave(torch.tensor(sizes))
    points=torch.randn(len(labels),3)
    plan=allocate(points,labels)
    assert len(plan['indices'])==1024
    assert torch.equal(labels[plan['indices']],plan['owner'])
    assert torch.equal(labels[plan['support']],plan['owner'][:,None].expand(-1,16))
    assert plan['allocation'].sum()==1024
    assert torch.equal(plan['indices'],allocate(points,labels)['indices'])
    assert plan['diagnostics']['uncovered_points']==(1100-1024 if len(sizes)>1024 else 0)
    if len(points)>=1024:assert plan['indices'].unique().numel()==1024


def test_largest_remainder_and_capacity():
    assert apportion(torch.tensor([1,1,4000]),1024).tolist()==[1,1,1022]
    a=apportion(torch.tensor([100,100,100]),10)
    assert a.tolist()==[4,3,3]


@pytest.mark.parametrize('points,labels',[(torch.empty(0,3),torch.empty(0,dtype=torch.long)),
    (torch.tensor([[float('nan'),0,1]]),torch.tensor([0])),(torch.ones(1,3),torch.tensor([-1]))])
def test_invalid_fails_closed(points,labels):
    with pytest.raises(ValueError):allocate(points,labels)


def fixture():
    torch.manual_seed(9);b,n,j,k,d=1,8,64,16,32
    net=LocalCenters(width=d,feature_dim=16)
    tokens=torch.randn(b,n,d,requires_grad=True);raw=torch.randn(b,n,j,3,requires_grad=True)
    anchor=torch.randn(b,n,3);radius=torch.ones(b,n)
    support=anchor[:,:,None]+torch.randn(b,n,k,3)*.2
    features=torch.randn(b,n,k,16,requires_grad=True);sp=torch.randn(b,n,16,requires_grad=True)
    mask=torch.ones(b,n,k,dtype=torch.bool);confidence=torch.ones(b,n,k)
    return net,[tokens,raw,anchor,radius,support,features,sp,mask,confidence]


def test_support_causality_gradients_and_bound():
    net,args=fixture();centers=net(*args);state=net.last
    assert centers.shape==(1,8,64,3) and torch.isfinite(centers).all()
    assert not state['fallback'].any()
    assert (state['residual'].abs()<=state['limit'][:,:,None,None]+1e-6).all()
    changed=list(args);changed[4]=args[4]+torch.tensor([.1,0,0])
    assert (net(*changed)-centers).abs().max()>.02
    centers.square().mean().backward()
    for p in net.parameters():assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0
    for a in [args[0],args[1],args[5],args[6]]:assert a.grad is not None and a.grad.norm()>0


def test_support_padding_and_controlled_fallback():
    net,args=fixture();args[7][...,2:]=False
    result=net(*args);assert net.last['fallback'].all()
    assert net.last['weights'][...,2:].count_nonzero()==0
    assert ((result-args[2][:,:,None]).abs()<=2).all()
    args[1].data.fill_(1e6)
    assert torch.isfinite(net(*args)).all()
    assert ((net(*args)-args[2][:,:,None]).abs()<=2.000001).all()


def test_reused_pool_gradient():
    import importlib.util,sys
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('_sp_pool_test',Path(__file__).resolve().parents[1]/'tokengs/models/unified_superpoints.py')
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    UnifiedQueryConfig,SuperpointQueryInitializer=module.UnifiedQueryConfig,module.SuperpointQueryInitializer
    torch.manual_seed(10);config=UnifiedQueryConfig(dim=16,heads=4,point_layers=1)
    module=SuperpointQueryInitializer(config)
    cloud=dict(points=torch.randn(24,3),features=torch.randn(24,16),scale=torch.tensor(1.),origin=torch.zeros(3),
        point_superpoint_ids=torch.arange(3).repeat_interleave(8),source_to_point=torch.arange(24))
    query=module(cloud)['query'];(query*torch.randn_like(query)).sum().backward()
    for name in ['point_encoder.layers.0.0.weight','local_shape.0.weight','point_weight.0.weight','position.0.weight']:
        grad=dict(module.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm()>0


def test_full_sp_initializer_reuses_pool_and_preserves_source_mapping(monkeypatch):
    import types,sys
    from pathlib import Path
    package=types.ModuleType('tokengs.models');package.__path__=[str(Path(__file__).resolve().parents[1]/'tokengs/models')]
    monkeypatch.setitem(sys.modules,'tokengs.models',package)
    from tokengs.models.unified_superpoints import UnifiedQueryConfig
    from sprecon.model import SpatialInitializer
    torch.manual_seed(11)
    module=SpatialInitializer(UnifiedQueryConfig(dim=16,heads=4,point_layers=1),width=32)
    n=40;points=torch.randn(n,3)
    cloud=dict(points=points,features=torch.zeros(n,16),scale=torch.tensor(1.),origin=torch.zeros(3),
        point_superpoint_ids=torch.arange(4).repeat_interleave(10),source_indices=torch.arange(n)*100,
        source_to_point=torch.arange(n))
    layer=torch.randn(1,2,1024,2048)
    seed=dict(rgb=torch.rand(1,2,3,256,256),omega=dict(patch_layers=[layer]*4,confidence=torch.rand(1,2,1,256,256)))
    out=module(cloud,seed)
    assert out['mu'].shape==(1,1024,3) and out['visual'].shape==(1,1024,2048)
    assert torch.equal(out['sp_owner'][0],cloud['point_superpoint_ids'][out['plan']['indices']])
    query=module.projection(out['sp_query']);(query*torch.randn_like(query)).mean().backward()
    for p in module.parameters():assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0


def test_b1_b2_identical_shared_initialization_and_b1_original_head(monkeypatch):
    import types,sys
    from pathlib import Path
    from torch import nn
    package=types.ModuleType('tokengs.models');package.__path__=[str(Path(__file__).resolve().parents[1]/'tokengs/models')]
    monkeypatch.setitem(sys.modules,'tokengs.models',package)
    from tokengs.models.unified_superpoints import UnifiedQueryConfig
    from sprecon.model import install
    def original_decode(*args):return 'original'
    def model():
        value=nn.Module();value.config=UnifiedQueryConfig(dim=16,heads=4,point_layers=1)
        value.core=nn.Module();value.core.reconstruction=nn.Module()
        native=value.core.reconstruction;native.opt=types.SimpleNamespace(enc_embed_dim=32)
        native.anchor_visual=nn.Linear(32,32);native._decode_partial_gaussians_at=original_decode
        value.core.prepare_memory=lambda *a:None;value.core.forward=lambda *a:None
        return value
    torch.manual_seed(42);b1=model();state=torch.get_rng_state().clone();install(b1,'B1')
    assert torch.equal(state,torch.get_rng_state())
    torch.manual_seed(42);b2=model();install(b2,'B2')
    one=b1.state_dict();two=b2.state_dict()
    assert all(torch.equal(v,two[k]) for k,v in one.items())
    assert b1.core.reconstruction._decode_partial_gaussians_at is original_decode
    assert not hasattr(b1.core.reconstruction,'sp_centers')


def test_shell_failure_receipt(tmp_path):
    import subprocess,sys,json
    from pathlib import Path
    script=tmp_path/'failure.sh'
    script.write_text(f'''#!/bin/bash
set -euo pipefail
trap 'rc=$?; {sys.executable} -m sprecon.failure {tmp_path} "$rc"' ERR
exit_code_test() {{ return 7; }}
exit_code_test
''')
    result=subprocess.run(['bash',str(script)],cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True)
    assert result.returncode==7
    assert json.loads((tmp_path/'FAILED.json').read_text())==dict(status='FAILED',exit_code=7)
