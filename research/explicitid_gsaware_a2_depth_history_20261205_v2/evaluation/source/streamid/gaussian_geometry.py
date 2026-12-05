"""Detached Gaussian geometry for memory attention; original anchors are immutable.

GS layout follows Reconstruction.decode_tokens: XYZ0:3, opacity3, scale4:7,
unit quaternion(wxyz)7:11, SH1 coefficients11:23. No head parameter is copied
or changed here. S2Tok's Weiszfeld and scene-radius/RoPE equations are reused;
world coordinates are NOT clamped to [-10,10] (preserve the actual scene gauge).
"""
import torch
from torch import nn
from torch.nn import functional as F
from .vendor.s2tok.rope3d import weighted_weiszfeld,cloud_center_and_radius


@torch.no_grad()
def gs_metadata(gaussians,children=16,iterations=8):
    if gaussians.ndim!=2 or gaussians.shape[-1]!=23 or gaussians.shape[0]%children:
        raise ValueError('Expected contiguous parent-grouped SH1 Gaussians [N*children,23]')
    with torch.autocast(gaussians.device.type,enabled=False):
        groups=gaussians.detach().float().reshape(-1,children,23)[...,:11].contiguous()
        if not torch.isfinite(groups).all():raise FloatingPointError('Nonfinite GS geometry in memory')
        opacity=groups[...,3]
        if (opacity<0).any() or (opacity>1).any() or (groups[...,4:7]<0).any():
            raise ValueError('Expected activated opacity/scale, not raw head logits')
        mass=opacity.sum(-1)
        weights=torch.where(mass[:,None]>1e-3,opacity,torch.ones_like(opacity))
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
        center=weighted_weiszfeld(groups[...,:3],weights,iterations)
        return dict(gs_attributes=groups,gs_center=center,gs_mass=mass)


@torch.no_grad()
def scene_frame(centers,mass,radius_floor=1e-4):
    """One common frame for ALL current/history Q/K in the causal append.

    Closest75% mass-weighted radius and geometric-median origin follow S2Tok.
    Uniform fallback covers transparent clouds; radius floor covers coincident
    groups. No future frame or ground truth contributes to this frame.
    """
    with torch.autocast(centers.device.type,enabled=False):
        x=centers.detach().float();w=mass.detach().float()
        if x.ndim!=2 or x.shape[-1]!=3 or w.shape!=(len(x),):raise ValueError('Scene geometry shape')
        if not len(x) or not torch.isfinite(x).all() or not torch.isfinite(w).all():raise ValueError('Invalid scene geometry')
        if float(w.sum())<=1e-8:w=torch.ones_like(w)
        w=w/w.sum().clamp_min(1e-12)
        origin,radius=cloud_center_and_radius(x,w)
        return origin,radius.clamp_min(radius_floor)


def quaternion_matrix(q):
    """wxyz -> rotation matrix; invariant to quaternion sign."""
    q=F.normalize(q,dim=-1,eps=1e-8)
    identity=torch.zeros_like(q);identity[...,0]=1
    q=torch.where(q.norm(dim=-1,keepdim=True)>1e-6,q,identity)
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)


@torch.no_grad()
def group_inputs(attributes,centers,radius):
    """13D/GS: relativeXYZ3, logScale3, trace-normalized covariance6, alpha1.

    Inputs detach here, but the shared MLP/pooling in GroupEncoder is trainable.
    Covariance avoids quaternion sign and isotropic-rotation ambiguity. Common
    scene-radius units make XYZ/log-scale comparable across the two directions.
    """
    with torch.autocast(attributes.device.type,enabled=False):
        a=attributes.detach().float();c=centers.detach().float();r=radius.detach().float().clamp_min(1e-8)
        xyz=(a[...,:3]-c[:,None])/r
        scales=a[...,4:7].clamp_min(1e-8)
        log_scale=(scales/r).clamp_min(1e-8).log()
        rotation=quaternion_matrix(a[...,7:11])
        covariance=(rotation*scales.square()[...,None,:])@rotation.transpose(-1,-2)
        covariance=covariance/covariance.diagonal(dim1=-2,dim2=-1).sum(-1)[...,None,None].clamp_min(1e-16)
        descriptor=torch.stack((covariance[...,0,0],covariance[...,1,1],covariance[...,2,2],
            covariance[...,0,1],covariance[...,0,2],covariance[...,1,2]),-1)
        return torch.cat((xyz,log_scale,descriptor,a[...,3:4]),-1)


class GaussianGroupEncoder(nn.Module):
    def __init__(self,dim=256):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(13,128),nn.GELU(),nn.Linear(128,dim),nn.GELU())
        self.norm=nn.LayerNorm(dim)

    def forward(self,attributes,centers,radius):
        inputs=group_inputs(attributes,centers,radius)
        feature=self.mlp(inputs)
        opacity=attributes.detach()[...,3].float();mass=opacity.sum(-1,keepdim=True)
        weights=torch.where(mass>1e-3,opacity,torch.ones_like(opacity))
        weights=(weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)).to(feature.dtype)
        return self.norm((feature*weights[...,None]).sum(-2))


@torch.no_grad()
def refresh_metadata(reconstruction,records,masks,children,iterations=8):
    """Re-decode changed spatial/color tokens only, AFTER both directions.

    Old input records are never mutated. Unobserved/new-object metadata remains
    byte-identical. This decode is detached and does not replace the final
    differentiable scene decode used for RGB learning.
    """
    indices=[m.nonzero().flatten() for m in masks]
    if not any(len(ix) for ix in indices):return records
    tokens=torch.cat([r['tokens'][ix] for r,ix in zip(records,indices)],0)[None]
    colors=torch.cat([r['color_tokens'][ix] for r,ix in zip(records,indices)],0)[None]
    anchors=torch.cat([r['anchors'][ix] for r,ix in zip(records,indices)],0)[None]
    radii=torch.cat([r['radii'][ix] for r,ix in zip(records,indices)],0)[None]
    gs=reconstruction.decode_tokens(tokens,colors,anchors,radii)[0]
    metadata=gs_metadata(gs,children,iterations);result=[];start=0
    for record,ix in zip(records,indices):
        out=dict(record);end=start+len(ix)
        for key,value in metadata.items():out[key]=record[key].index_copy(0,ix,value[start:end])
        result.append(out);start=end
    return result
