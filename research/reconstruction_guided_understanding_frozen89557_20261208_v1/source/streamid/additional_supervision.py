"""A2 causal render-pair enumeration and AnySplat MSE depth adaptation."""
import math
import torch
from torch.nn import functional as F


def context_render_pairs(contexts):
    return [(t,j) for t in range(contexts) for j in range(t+1)]


def historical_context_pairs(contexts):
    return [(t,j) for t,j in context_render_pairs(contexts) if j<t]


def context_depth_targets(geometry,image_size,detach=False):
    # Official AnySplat depth_dict['depth'] is the trainable predicted depth;
    # detach=False must preserve the reference-side student-depth gradient.
    depth=geometry['depth'].float()
    if detach:depth=depth.detach()
    confidence=geometry['depth_confidence'].detach().float()
    if depth.ndim!=5 or depth.shape[-1]!=1:raise ValueError('Expected B,T,H,W,1 predicted depth')
    if confidence.ndim==5 and confidence.shape[-1]==1:confidence=confidence[...,0]
    if confidence.shape!=depth.shape[:-1]:raise ValueError('Depth confidence shape mismatch')
    b,t,h,w,_=depth.shape
    depth=F.interpolate(depth.permute(0,1,4,2,3).flatten(0,1),size=(image_size,image_size),mode='bilinear',align_corners=False).reshape(b,t,1,image_size,image_size)
    confidence=F.interpolate(confidence.reshape(b*t,1,h,w),size=(image_size,image_size),mode='bilinear',align_corners=False).reshape_as(depth)
    return depth,confidence


def render_depth_consistency(rendered,reference,confidence,keep_fraction=.3,detach=False,
                             normalize_by_mean=False,use_alpha_mask=False,alpha=None,alpha_threshold=.05):
    """Official AnySplat F.mse_loss, optionally adapted via explicit switches.

    Defaults: no detach, no depth normalization, no alpha filter. Reference
    validity/confidence mask is nondifferentiable; reference DEPTH is not.
    User requests highest30%; official encoder uses >quantile(.3), i.e. ~70%.
    This adaptation selects ceil(valid_count*.3) per view with stable ties.
    Each scene-view returns one mean; caller averages three Context pairs.
    """
    if not 0<keep_fraction<=1:raise ValueError('Invalid depth confidence fraction')
    if not (rendered.shape==reference.shape==confidence.shape):raise ValueError('Depth shape mismatch')
    if use_alpha_mask and (alpha is None or alpha.shape!=rendered.shape):raise ValueError('Alpha mask requested without matching alpha')
    if not torch.isfinite(rendered).all():raise FloatingPointError('Nonfinite rendered depth')
    with torch.autocast(rendered.device.type,enabled=False):
        pred=rendered.float();ref=reference.float();conf=confidence.detach().float()
        if detach:ref=ref.detach()
        losses=[];valid_count=selected_count=used_count=0;ref_min=[];ref_max=[]
        for index,(p,r,c) in enumerate(zip(pred.flatten(0,1),ref.flatten(0,1),conf.flatten(0,1))):
            with torch.no_grad():
                valid=torch.isfinite(r)&(r>0)&torch.isfinite(c);count=int(valid.sum());valid_count+=count
                if count==0:raise ValueError('No valid reference depth; refuse skipped supervision')
                indices=valid.flatten().nonzero().flatten();number=max(1,math.ceil(count*keep_fraction))
                chosen=indices[torch.argsort(c.flatten()[indices],descending=True,stable=True)[:number]];selected_count+=number
                if use_alpha_mask:
                    a=alpha.detach().flatten(0,1)[index]
                    if not torch.isfinite(a).all():raise FloatingPointError('Nonfinite render alpha')
                    chosen=chosen[a.flatten()[chosen]>alpha_threshold]
                used_count+=len(chosen)
                if not len(chosen):raise ValueError('Empty optional alpha depth mask')
                ref_min.append(float(r.flatten()[chosen].min()));ref_max.append(float(r.flatten()[chosen].max()))
            residual_p=p.flatten()[chosen];residual_r=r.flatten()[chosen]
            if normalize_by_mean:
                # Compatibility switch, disabled for the official recipe.
                scale=r[valid].detach().mean().clamp_min(1e-6);residual_p=residual_p/scale;residual_r=residual_r/scale
            losses.append(F.mse_loss(residual_p,residual_r))
        loss=torch.stack(losses).mean()
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite depth consistency MSE')
    return loss,dict(reference_valid_pixels=valid_count,selected_pixels=selected_count,used_pixels=used_count,
                     selected_coverage=used_count/max(1,selected_count),reference_selected_min=min(ref_min),reference_selected_max=max(ref_max))
