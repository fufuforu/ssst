"""Context-only, stop-target depth consistency and causal historical view pairs."""
import math
import torch
from torch.nn import functional as F


def historical_context_pairs(contexts):
    """Scene prefix t can supervise observations j<t; never a future view."""
    return [(t,j) for t in range(contexts) for j in range(t)]


def context_depth_targets(geometry, image_size):
    # Backbone depth is [B,T,H,W,1], confidence is [B,T,H,W].
    depth=geometry['depth'].detach().float()
    confidence=geometry['depth_confidence'].detach().float()
    if depth.ndim!=5 or depth.shape[-1]!=1:raise ValueError('Expected B,T,H,W,1 predicted depth')
    if confidence.ndim==5 and confidence.shape[-1]==1:confidence=confidence[...,0]
    if confidence.shape!=depth.shape[:-1]:raise ValueError('Depth confidence shape mismatch')
    b,t,h,w,_=depth.shape
    depth=F.interpolate(depth.permute(0,1,4,2,3).flatten(0,1),size=(image_size,image_size),mode='bilinear',align_corners=False).reshape(b,t,1,image_size,image_size)
    confidence=F.interpolate(confidence.reshape(b*t,1,h,w),size=(image_size,image_size),mode='bilinear',align_corners=False).reshape_as(depth)
    return depth,confidence


def render_depth_consistency(rendered,alpha,reference,confidence,keep_fraction=.3,alpha_threshold=.05):
    """Relative MSE of gsplat expected camera-z depth (RGB+ED).

    Select exactly ceil(valid-reference-pixels * keep_fraction) by frozen teacher
    confidence BEFORE alpha masking. No GT depth, scale fit or target gradient.
    Return coverage, so an empty/transparent rendering cannot look successful.
    """
    if not 0<keep_fraction<=1:raise ValueError('Invalid depth confidence fraction')
    if not (rendered.shape==alpha.shape==reference.shape==confidence.shape):raise ValueError('Depth shape mismatch')
    if not torch.isfinite(rendered).all() or not torch.isfinite(alpha).all():raise FloatingPointError('Nonfinite render depth/alpha')
    with torch.autocast(rendered.device.type,enabled=False):
        pred=rendered.float();ref=reference.detach().float();conf=confidence.detach().float()
        losses=[];selected_count=covered_count=valid_count=0
        for p,a,r,c in zip(pred.flatten(0,1),alpha.detach().flatten(0,1),ref.flatten(0,1),conf.flatten(0,1)):
            valid=torch.isfinite(r)&(r>0)&torch.isfinite(c)
            count=int(valid.sum());valid_count+=count
            if count==0:continue
            indices=valid.flatten().nonzero().flatten()
            number=max(1,math.ceil(count*keep_fraction))
            chosen=indices[torch.argsort(c.flatten()[indices],descending=True,stable=True)[:number]]
            selected_count+=number;chosen=chosen[a.flatten()[chosen]>alpha_threshold];covered_count+=len(chosen)
            if len(chosen):
                # Mean reference depth fixes the numerical scale without fitting predictions.
                scale=r[valid].mean().clamp_min(1e-6)
                losses.append(((p.flatten()[chosen]-r.flatten()[chosen])/scale).square().mean())
        loss=torch.stack(losses).mean() if losses else pred.sum()*0
    return loss,dict(reference_valid_pixels=valid_count,selected_pixels=selected_count,covered_pixels=covered_count,
                     selected_coverage=covered_count/max(1,selected_count))
