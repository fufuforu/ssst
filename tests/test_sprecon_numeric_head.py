import math
import pytest
import torch
from sprecon.numeric_head import anchored_from_raw,legacy_from_raw,witness


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_discarded_expm1_causes_exact_xyz_nan_pattern(dtype):
    raw=torch.zeros(1,1,64,10,dtype=dtype);raw[...,6]=1
    raw[0,0,7,:3]=torch.tensor([100.,-100.,100.],dtype=dtype)
    proof=witness(raw,1-math.log(.075),.075)
    assert proof['unused_absolute_position_inf']==3
    assert proof['original_xyz_gradient_nan']==3
    assert proof['active_forward_finite'] and proof['active_forward_exactly_equal']
    assert proof['original_shape_gradient_finite'] and proof['repaired_gradient_finite']
    assert proof['repaired_xyz_gradient_nonzero']


def test_normal_forward_and_gradients_preserve_original_anchored_rule():
    torch.manual_seed(17)
    original=torch.randn(2,3,64,10,requires_grad=True)
    repaired=original.detach().clone().requires_grad_(True)
    mu=torch.randn(2,3,3);radius=torch.rand(2,3)+.01
    shift=1-math.log(.075)
    activated=legacy_from_raw(original,shift,.075)
    a=torch.cat(((mu[:,:,None]+radius[:,:,None,None]*original[...,:3]).flatten(1,2),activated[...,3:]),-1)
    b=anchored_from_raw(repaired,mu,radius,shift,.075)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    weight=torch.randn_like(a);(a*weight).sum().backward();(b*weight).sum().backward()
    torch.testing.assert_close(original.grad,repaired.grad,rtol=1e-6,atol=1e-6)


def test_offsets_remain_unbounded_and_all_shape_channels_receive_gradients():
    raw=torch.randn(1,1,64,10);raw[...,:3]=1000;raw.requires_grad_()
    value=anchored_from_raw(raw,torch.zeros(1,1,3),torch.ones(1,1),1-math.log(.075),.075)
    assert (value[...,:3]==1000).all()
    (value*torch.randn_like(value)).sum().backward()
    assert torch.isfinite(raw.grad).all()
    assert (raw.grad.abs().sum(dim=(0,1,2))>0).all()


def test_actual_linear_head_reproduces_logged_6144_weight_and_3_bias_nans():
    from torch import nn
    from sprecon.numeric_head import install
    class Head(nn.Module):
        def __init__(self):
            super().__init__();self.deconv=nn.Linear(2048,640);self.scale_cap=.075;self.scale_shift=1-math.log(.075)
            with torch.no_grad():
                self.deconv.weight.zero_();self.deconv.bias.zero_()
                self.deconv.bias.view(64,10)[:,6]=1
                self.deconv.bias.view(64,10)[7,:3]=torch.tensor([100.,-100.,100.])
        def forward(self,tokens):
            raw=self.deconv(tokens).reshape(1,1,64,10)
            return legacy_from_raw(raw,self.scale_shift,self.scale_cap)
    native=nn.Module();native.non_rgb_activation_head=Head()
    tokens=torch.zeros(1,1,2048);mu=torch.zeros(1,1,3);radius=torch.full((1,1),.01)
    raw=native.non_rgb_activation_head.deconv(tokens).reshape(1,1,64,10)
    value=native.non_rgb_activation_head(tokens)
    original=torch.cat(((mu[:,:,None]+radius[:,:,None,None]*raw[...,:3]).flatten(1,2),value[...,3:]),-1)
    assert torch.isfinite(original).all()
    original.sum().backward()
    assert torch.isnan(native.non_rgb_activation_head.deconv.weight.grad).sum()==6144
    assert torch.isnan(native.non_rgb_activation_head.deconv.bias.grad).sum()==3
    state={name:p.detach().clone() for name,p in native.state_dict().items()}
    native.zero_grad(set_to_none=True);install(native)
    repaired=native._decode_partial_gaussians_at(tokens,mu,radius)
    torch.testing.assert_close(original,repaired,atol=0,rtol=0)
    repaired.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in native.parameters())
    assert all(torch.equal(value,native.state_dict()[name]) for name,value in state.items())
