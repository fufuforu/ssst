from pathlib import Path
import torch
from streamid.anchors import seed_anchors
from streamid.config import Config
from streamid.fps_validation import spatial_correspondence,render_difference


def test_default_fps_exactly_matches_mature_reference_including_order():
    ns={};exec(Path(__file__).with_name('a2_seed_anchors.py.txt').read_text(),ns)
    torch.manual_seed(91)
    for shape,count in (((1,1,8,8,3),8),((2,1,12,12,3),30)):
        points=torch.rand(shape);confidence=torch.rand(shape[:-1]);rgb=torch.rand(shape[0],shape[1],3,shape[2],shape[3])
        old=ns['seed_anchors'](points,confidence,rgb,count,return_source_indices=True)
        new=seed_anchors(points,confidence,rgb,count,return_source_indices=True,sampling=Config().anchor_sampling)
        for a,b in zip(old,new):torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_spatial_matching_handles_permutations_but_rejects_shifted_geometry():
    torch.manual_seed(1);x=torch.rand(32,3);permutation=torch.randperm(32)
    indices,report=spatial_correspondence(x,x[permutation])
    torch.testing.assert_close(x,x[permutation][indices],atol=0,rtol=0)
    assert report['passed']
    assert not spatial_correspondence(x,x+1)[1]['passed']


def test_render_gate_rejects_rgb_mask_geometry_errors_and_empty_renders():
    good=dict(rgb=torch.ones(1,1,3,8,8)*.5,depth=torch.ones(1,1,1,8,8),
        alpha=torch.ones(1,1,1,8,8)*.5,masks=torch.ones(1,1,3,8,8)/3)
    assert render_difference(good,good)['passed']
    for key,delta in [('rgb',.01),('depth',.01),('masks',.01),('alpha',.01)]:
        bad={k:v.clone() for k,v in good.items()};bad[key]+=delta
        assert not render_difference(good,bad)['passed']
    empty={k:torch.zeros_like(v) for k,v in good.items()}
    assert not render_difference(empty,empty)['passed']
