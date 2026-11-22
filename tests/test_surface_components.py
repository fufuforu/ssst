import pytest
import torch
from sprecon.surface_components import partition,SurfaceCenters
from sprecon.model import LocalCenters


def planes():
    xy=torch.cartesian_prod(torch.arange(2),torch.arange(4)).float()*.01
    p=torch.cat([torch.cat([xy,torch.zeros(8,1)],-1),torch.cat([xy,torch.ones(8,1)*.3],-1)])
    return p[None,None]


def inputs(p=None):
    p=planes() if p is None else p
    return [torch.randn(1,1,8,requires_grad=True),torch.randn(1,1,64,3,requires_grad=True),
            torch.zeros(1,1,3),torch.ones(1,1)*.1,p,
            torch.randn(1,1,p.shape[-2],5,requires_grad=True),torch.randn(1,1,5,requires_grad=True),
            torch.ones(p.shape[:-1],dtype=torch.bool),torch.ones(p.shape[:-1])*.8]


def test_layers_and_quotas():
    p=planes();plan=partition(p,torch.ones(p.shape[:-1],dtype=torch.bool))
    assert plan['component_count'].item()==2
    assert sorted(plan['quotas'][plan['quotas']>0].tolist())==[32,32]
    assert plan['allowed'].sum(-1).eq(8).all()
    assert plan['quotas'].sum().item()==64


def test_plane_and_thin_connected():
    for p in (planes()[...,:8,:],torch.stack([torch.arange(16)*.01,torch.zeros(16),torch.zeros(16)],-1)[None,None]):
        plan=partition(p,torch.ones(p.shape[:-1],dtype=torch.bool))
        assert plan['component_count'].item()==1
        assert plan['quotas'].sum().item()==64


def test_unequal_component_small_patch_retained():
    p=planes();mask=torch.ones(1,1,16,dtype=torch.bool);mask[...,11:]=False
    plan=partition(p,mask)
    assert plan['component_count'].item()==2
    assert plan['quotas'][plan['quotas']>0].min()>0
    assert plan['quotas'].sum().item()==64
    assert not plan['allowed'][...,11:].any()


def test_weights_and_gradient_and_noncollapse():
    torch.manual_seed(4);net=SurfaceCenters(8,5);args=inputs();out=net(*args);state=net.last
    assert state['weights'][~state['allowed']].eq(0).all()
    assert torch.allclose(state['weights'].sum(-1),torch.ones(1,1,64))
    assert (state['residual'].norm(dim=-1)<=.2*state['gap']+1e-6).all()
    assert out[...,:32,:].std(dim=-2).norm()>1e-3
    out.square().sum().backward()
    for parameter in net.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum()>0
    for index in (0,1,5,6):assert torch.isfinite(args[index].grad).all()


def test_component_intervention_does_not_move_other_children():
    torch.manual_seed(7);net=SurfaceCenters(8,5);args=inputs();before=net(*args).detach();owner=net.last['owner'].clone()
    changed=list(args);changed[4]=args[4].clone();changed[4][...,8:,0]+=.002
    after=net(*changed).detach()
    unaffected=owner==0
    assert torch.equal(before[unaffected],after[unaffected])
    assert (before[~unaffected]-after[~unaffected]).abs().sum()>0


@pytest.mark.parametrize('count',[0,1,2,3])
def test_empty_small_and_invalid_padding(count):
    args=inputs();args[7][...,count:]=False;args[4][...,count:,:]=float('nan');args[5].data[...,count:,:]=float('nan');args[8][...,count:]=float('nan')
    net=SurfaceCenters(8,5);out=net(*args)
    assert torch.isfinite(out).all()
    assert net.last['quotas'].sum().item()==64
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_same_parameter_initialization():
    torch.manual_seed(44);base=LocalCenters(8,5)
    torch.manual_seed(44);new=SurfaceCenters(8,5)
    assert base.state_dict().keys()==new.state_dict().keys()
    assert all(torch.equal(v,new.state_dict()[k]) for k,v in base.state_dict().items())


def test_exact_full_budget_vectorized():
    p=planes().expand(1,1024,16,3).clone();mask=torch.ones(1,1024,16,dtype=torch.bool)
    plan=partition(p,mask)
    assert plan['owner'].shape==(1,1024,64)
    assert plan['quotas'].sum(-1).eq(64).all()
    assert plan['quotas'].sum().item()==65536


def test_bfloat16_autocast_and_backward():
    net=SurfaceCenters(8,5);args=inputs()
    with torch.autocast('cpu',dtype=torch.bfloat16):out=net(*args)
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
