from pathlib import Path
from types import SimpleNamespace
import ast,math,shutil
import pytest
import torch
from torch import nn
from sprecon.allocation import allocate
from sprecon.budget_variant import budget,patch_baseline,trainer,exporter
from sprecon.numeric_head import install,anchored_from_raw

BASE=Path(__file__).resolve().parents[1]/'experiments/superpoint_token_reconstruction_20261121_v1'

@pytest.mark.parametrize('tokens,children',[(1024,64),(4096,8)])
def test_exact_budget_and_finite_free_offset_backward(tokens,children):
    assert budget(dict(token_count=tokens,children_per_token=children,num_gaussians=tokens*children))==(tokens,children)
    native=nn.Module();native.non_rgb_activation_head=nn.Module();h=native.non_rgb_activation_head
    h.deconv=nn.Linear(4,children*10);h.scale_cap=.075;h.scale_shift=1-math.log(h.scale_cap)
    install(native);q=torch.randn(1,tokens,4,requires_grad=True);mu=torch.randn(1,tokens,3);r=torch.rand(1,tokens)+.01
    out=native._decode_partial_gaussians_at(q,mu,r);assert out.shape==(1,tokens*children,10)
    raw=h.deconv(q).reshape(1,tokens,children,10)
    assert torch.equal(out[...,:3],(mu[:,:,None]+r[:,:,None,None]*raw[...,:3]).flatten(1,2))
    out.square().mean().backward();assert torch.isfinite(q.grad).all() and q.grad.abs().sum()>0
    assert h.deconv.weight.grad.abs().sum()>0

@pytest.mark.parametrize('points,groups',[(5000,4),(21,3)])
def test_4096_superpoint_allocation_exact_provenance(points,groups):
    torch.manual_seed(42);p=torch.randn(points,3);labels=torch.arange(points)%groups
    plan=allocate(p,labels,budget=4096)
    assert plan['indices'].shape==(4096,) and plan['allocation'].sum()==4096
    assert torch.equal(labels[plan['indices']],plan['owner'])
    assert plan['diagnostics']['invalid_anchor_fraction']==0
    assert plan['indices'].unique().numel()==min(points,4096)

@pytest.fixture
def patched(tmp_path):
    for name in ['qp_anchor_joint4.py','dynamic_panoptic_controller.py']:
        p=tmp_path/'tokengs/models'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(BASE/'model_code/tokengs/models'/name,p)
    patch_baseline(tmp_path);return tmp_path

@pytest.mark.parametrize('children',[8,64])
def test_actual_semantic_child_grouping_and_gradients(patched,children):
    text=(patched/'tokengs/models/dynamic_panoptic_controller.py').read_text();tree=ast.parse(text)
    method=next(f for cls in tree.body if isinstance(cls,ast.ClassDef) for f in cls.body if isinstance(f,ast.FunctionDef) and f.name=='gaussian_child_features')
    namespace={'torch':torch};exec(compile(ast.Module(body=[method],type_ignores=[]),'actual_semantic_child_method','exec'),namespace)
    dummy=SimpleNamespace(child_index_embedding=nn.Embedding(64,16),child_mlp=nn.Linear(256+14+16,256))
    a=torch.randn(1,3,256,requires_grad=True);fa=torch.randn(1,3,256,requires_grad=True)
    gs=torch.randn(1,3*children,23);gs[...,4:7]=.1
    out,res=namespace['gaussian_child_features'](dummy,a,fa,gs,torch.zeros(1,3,3),torch.ones(1,3))
    assert out.shape==(1,3*children,256) and res.shape==(1,3,children,256)
    out.square().mean().backward();assert torch.isfinite(a.grad).all()
    assert dummy.child_index_embedding.weight.grad[:children].abs().sum()>0
    if children<64:assert dummy.child_index_embedding.weight.grad[children:].count_nonzero()==0


def test_sealed_trainer_and_exporter_share_budget_constructor():
    t=trainer((BASE/'source/sprecon/train.py').read_text())
    e=exporter((BASE.parent/'superpoint_surface_components_20261122_v2/siu3r_protocol/export_original.py').read_text())
    for text in [t,e]:
        assert 'native_options=native_options(cfg)' in text and 'sprecon.budget_variant import' in text
        ast.parse(text)
    assert 'NumericHeadGuard' not in t and 'replay_source' not in t
    assert 'sam_cache_parity' in t and '4172' in t

@pytest.mark.parametrize('tokens,children,total',[(4096,8,65536),(0,8,0),(4096,0,0),(4096,65,266240),(True,8,8)])
def test_invalid_budget_rejected(tokens,children,total):
    with pytest.raises(ValueError):budget(dict(token_count=tokens,children_per_token=children,num_gaussians=total))
