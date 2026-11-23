"""Avoid backward through discarded absolute-position expm1 in anchored heads.

Centers remain a+r*raw (B1); shape/rotation use exactly the original activations.
No clamp, NaN replacement, sample skipping, loss or optimizer change.
"""
import math,types
import torch
from torch.nn import functional as F


def shape_from_raw(raw,scale_shift,scale_cap):
    values=raw.reshape(raw.shape[0],-1,10)
    scaling=torch.exp((values[...,3:6]-scale_shift).clamp(max=math.log(scale_cap)))
    rotation=F.normalize(values[...,6:10],dim=-1)
    return torch.cat((scaling,rotation),-1)


def legacy_from_raw(raw,scale_shift,scale_cap):
    values=raw.reshape(raw.shape[0],-1,10)
    position=torch.sign(values[...,:3])*torch.expm1(values[...,:3].abs())
    return torch.cat((position,shape_from_raw(raw,scale_shift,scale_cap)),-1)


def anchored_from_raw(raw,mu,radius,scale_shift,scale_cap):
    pos=mu[:,:,None,:]+radius[:,:,None,None]*raw[...,:3].float()
    return torch.cat((pos.flatten(1,2),shape_from_raw(raw,scale_shift,scale_cap).float()),-1)


def install(native):
    def decode(self,tokens,mu,radius):
        head=self.non_rgb_activation_head
        raw=head.deconv(tokens).reshape(*tokens.shape[:2],head.deconv.out_features//10,10)
        return anchored_from_raw(raw,mu,radius,head.scale_shift,head.scale_cap)
    native._decode_partial_gaussians_at=types.MethodType(decode,native)


def witness(raw,scale_shift,scale_cap):
    """Unit VJP using the actual overflowing raw values; original vs repaired graph."""
    raw=raw.detach().cpu()
    if raw.ndim==3:raw=raw[:,None]
    mu=torch.zeros(raw.shape[0],raw.shape[1],3);radius=torch.ones(raw.shape[:2])
    original=raw.clone().requires_grad_(True)
    absolute=legacy_from_raw(original,scale_shift,scale_cap)
    used=torch.cat((original[...,:3].float().flatten(1,2),absolute[...,3:].float()),-1)
    used.sum().backward()
    repaired=raw.clone().requires_grad_(True)
    safe=anchored_from_raw(repaired,mu,radius,scale_shift,scale_cap);safe.sum().backward()
    parity=torch.equal(used.detach(),safe.detach())
    result=dict(raw_xyz_max=float(raw[...,:3].abs().max()),unused_absolute_position_inf=int(torch.isinf(absolute[...,:3]).sum()),
        active_forward_finite=bool(torch.isfinite(used).all()),active_forward_exactly_equal=parity,
        original_xyz_gradient_nan=int(torch.isnan(original.grad[...,:3]).sum()),
        original_shape_gradient_finite=bool(torch.isfinite(original.grad[...,3:]).all()),
        repaired_gradient_finite=bool(torch.isfinite(repaired.grad).all()),
        repaired_xyz_gradient_nonzero=bool((repaired.grad[...,:3]!=0).all()))
    return result
