"""Regression witnesses for FPS query-rank instability and feature criteria."""
import torch
from streamid.anchors import seed_anchors
from streamid.gpu_preflight import compare


def test_fps_rank_swap_does_not_rebind_query_slots():
    # Greedy FPS starts at opposite corners after a 1e-5 perturbation. Sites
    # remain the same; a query slot must retain its source-pixel identity.
    y,x=torch.meshgrid(torch.arange(4),torch.arange(4),indexing='ij')
    points=torch.stack((x,y,torch.ones_like(x)),-1).float()[None,None]
    changed=points.clone();changed[0,0,3,3,0]+=1e-5
    confidence=torch.ones(1,1,4,4);rgb=torch.zeros(1,1,3,4,4)
    a=seed_anchors(points,confidence,rgb,8,return_source_indices=True)
    b=seed_anchors(changed,confidence,rgb,8,return_source_indices=True)
    assert torch.equal(a[3],b[3])
    assert torch.equal(a[3],a[3].sort().values)
    torch.testing.assert_close(a[0],b[0],atol=2e-5,rtol=0)
    # Selection still includes the original FPS coverage sites.
    assert a[3].tolist()==[[0,1,2,3,5,10,12,15]]


def test_source_identity_requires_exact_comparison():
    # float allclose would accept a different pixel at this magnitude.
    x=torch.tensor([[[100000.]]]);y=x+1
    assert torch.allclose(x,y,atol=1e-4,rtol=1e-4)
    assert not compare({'anchor_source':x},{'anchor_source':y})['passed']


def test_feature_gate_checks_consumed_interface_and_raw_error():
    x=torch.tensor([[[[1000.,-1000.,0.,.001]]]])
    y=x.clone();y[...,2]+=2e-4
    report=compare({'geometry/features/0':x},{'geometry/features/0':y})
    assert report['passed'] and not report['fields']['geometry/features/0']['raw_allclose']
    # LayerNorm alone would hide a large affine drift; raw error must reject it.
    assert not compare({'geometry/features/0':x},{'geometry/features/0':x*1.01})['passed']
    z=x.clone();z[...,2]+=1
    assert not compare({'geometry/features/0':x},{'geometry/features/0':z})['passed']
    assert not compare({'tokens':x},{'tokens':y})['passed']
