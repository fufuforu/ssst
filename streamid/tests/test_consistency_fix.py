"""Regression witnesses for FPS query-rank instability and feature criteria."""
import torch
from streamid.anchors import seed_anchors
from streamid.gpu_preflight import compare
import pytest


@pytest.mark.parametrize('count',[8,10,16])
def test_image_grid_anchors_are_continuous_and_keep_scene_coordinates(count):
    torch.manual_seed(0)
    points=torch.rand(1,1,8,8,3)+torch.tensor([10.,20.,30.])
    changed=points+torch.randn_like(points)*1e-6
    confidence=torch.rand(1,1,8,8);rgb=torch.rand(1,1,3,8,8)
    a=seed_anchors(points,confidence,rgb,count,return_source_indices=True,sampling='image_grid')
    # Even a reversed confidence map cannot reassign a learned query slot.
    b=seed_anchors(changed,1-confidence,rgb,count,return_source_indices=True,sampling='image_grid')
    assert torch.equal(a[3],b[3]) and a[3].unique().numel()==count
    assert a[0].shape==(1,count,3)
    torch.testing.assert_close(a[0][0],points.reshape(-1,3)[a[3][0]],atol=0,rtol=0)
    torch.testing.assert_close(a[0],b[0],atol=1e-5,rtol=0)
    torch.testing.assert_close(a[1],b[1],atol=1e-5,rtol=0)


def test_fps_rank_swap_does_not_rebind_query_slots():
    # Greedy FPS starts at opposite corners after a 1e-5 perturbation. Sites
    # remain the same; a query slot must retain its source-pixel identity.
    y,x=torch.meshgrid(torch.arange(4),torch.arange(4),indexing='ij')
    points=torch.stack((x,y,torch.ones_like(x)),-1).float()[None,None]
    changed=points.clone();changed[0,0,3,3,0]+=1e-5
    confidence=torch.ones(1,1,4,4);rgb=torch.zeros(1,1,3,4,4)
    a=seed_anchors(points,confidence,rgb,8,return_source_indices=True,sampling='fps_sorted')
    b=seed_anchors(changed,confidence,rgb,8,return_source_indices=True,sampling='fps_sorted')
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


def test_geometry_uses_point_displacement_without_relaxing_other_gs_attributes():
    x=torch.tensor([[[[0.,0.,10.,.01]]]]);y=x.clone();y[...,0]+=2e-4
    assert not torch.allclose(x,y,atol=1e-4,rtol=1e-4)
    assert compare({'gaussians':x},{'gaussians':y})['passed']
    y[...,3]+=.002
    assert not compare({'gaussians':x},{'gaussians':y})['passed']
    y=x.clone();y[...,0]+=.01
    assert not compare({'anchors':x[...,:3]},{'anchors':y[...,:3]})['passed']


def test_dense_pointmap_caps_both_relative_error_and_worst_outlier():
    x=torch.ones(1,4,32,32,3)
    y=x.clone();y[0,0,0,0,0]+=.0003
    result=compare({'geometry/points':x},{'geometry/points':y})
    assert result['passed'] and not result['fields']['geometry/points']['raw_allclose']
    # Large coherent drift and isolated outliers must both be rejected.
    assert not compare({'geometry/points':x},{'geometry/points':x+.0001})['passed']
    x=torch.ones(1,4,256,256,3)
    y=x.clone();y[0,0,0,0,0]+=.003
    result=compare({'geometry/points':x},{'geometry/points':y})
    assert result['fields']['geometry/points']['raw_relative_l2']<1e-5
    assert not result['passed']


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
