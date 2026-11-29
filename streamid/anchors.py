"""Context-only, detached geometry/proposal selection; trainable content pooling."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


def unproject(depth, k, c2w):
    b,v,_,h,w = depth.shape
    y,x = torch.meshgrid(torch.arange(h,device=depth.device),torch.arange(w,device=depth.device),indexing='ij')
    pixels = torch.stack((x+.5,y+.5,torch.ones_like(x)),-1).float()
    camera = torch.einsum('bvij,hwj->bvhwi',torch.linalg.inv(k),pixels)*depth.permute(0,1,3,4,2)
    return torch.einsum('bvij,bvhwj->bvhwi',c2w[...,:3,:3],camera)+c2w[...,:3,3][:,:,None,None]


@torch.no_grad()
def seed_anchors(points, confidence, rgb, count=1024, candidate_side=48, return_source_indices=False, sampling='fps'):
    """Per-view image-grid coverage, confidence filtering, deterministic 3D FPS.

    Keep top confidence point per grid cell before FPS (not global top-k).
    FPS chooses a set, not a query identity: order the selected sites by source
    pixel before binding learnable slot embeddings. Near-tied FPS distances can
    swap greedy ranks under harmless parallel/cache floating-point roundoff.
    Returns scene coordinates, kNN support radius and RGB content, no GT input.
    """
    if count<2: raise ValueError("At least two reconstruction anchors required")
    if sampling not in ('fps','image_grid'):raise ValueError('Unknown anchor sampling: '+sampling)
    b,v,h,w,_ = points.shape
    if confidence.ndim==5: confidence=confidence.squeeze(2)
    colors=F.interpolate(rgb.flatten(0,1),size=(h,w),mode='bilinear',align_corners=False).reshape(b,v,3,h,w).permute(0,1,3,4,2)
    outputs=[]
    for bi in range(b):
        if sampling=='image_grid':
            # Static image sites provide stable query identities. Their XYZ is
            # still the causal pointmap prediction in the common scene gauge.
            # No confidence argmax, distance argmax, or data-dependent ordering.
            if v!=1:raise ValueError('Image-grid anchors expect one view per flattened frame')
            cols=min(w,int(count**.5+.999999));rows=(count+cols-1)//cols
            if rows>h:raise ValueError('More anchors requested than available source pixels')
            yy=((torch.arange(rows,device=points.device)+.5)*h/rows).long()
            xx=((torch.arange(cols,device=points.device)+.5)*w/cols).long()
            ids=(yy[:,None]*w+xx[None,:]).flatten()[:count]
            mu=points[bi].reshape(-1,3)[ids]
            col=colors[bi].reshape(-1,3)[ids]
            if not torch.isfinite(mu).all():
                raise ValueError('Nonfinite causal pointmap at image-grid anchor; refusing fabricated geometry')
            d=torch.cdist(mu,mu);d.fill_diagonal_(torch.inf)
            ell=(mu-mu.mean(0)).square().sum(-1).mean().sqrt().clamp_min(.05)
            radius=d.topk(min(6,count-1),largest=False).values[:,-1].clamp(min=.01*ell,max=.3*ell)
            outputs.append((mu,radius,col,ids));continue
        valid=torch.isfinite(points[bi]).all(-1)&torch.isfinite(confidence[bi])
        ids=[]
        for vi in range(v):
            # Moderate threshold, separately per view: retain 80% rather than erase small objects.
            vals=confidence[bi,vi][valid[vi]]
            if not vals.numel(): continue
            keep=valid[vi]&(confidence[bi,vi]>=vals.quantile(.2))
            score=confidence[bi,vi].masked_fill(~keep,-torch.inf)[None,None]
            _,index=F.adaptive_max_pool2d(score,(min(h,candidate_side),min(w,candidate_side)),return_indices=True)
            local=index.flatten(); local=local[keep.flatten()[local]]
            ids.append(local+vi*h*w)
        if not ids: raise ValueError('No valid VGGT points; refusing fabricated anchors')
        ids=torch.cat(ids).unique(sorted=True)
        p=points[bi].reshape(-1,3)[ids]; col=colors[bi].reshape(-1,3)[ids]
        chosen=[]; dist=torch.full((len(p),),torch.inf,device=p.device)
        far=(p-p.mean(0)).square().sum(-1).argmax()
        for _ in range(min(count,len(p))):
            chosen.append(far); dist=torch.minimum(dist,(p-p[far]).square().sum(-1)); dist[torch.stack(chosen)]=-1
            far=dist.argmax()
        ix=torch.stack(chosen)
        ix=ix[ids[ix].argsort()]
        if len(ix)<count: ix=ix.repeat((count+len(ix)-1)//len(ix))[:count]
        mu=p[ix]
        d=torch.cdist(mu,mu); d.fill_diagonal_(torch.inf)
        # Sixth-neighbor radius; duplicated/degenerate points use scene-relative floor.
        ell=(p-p.mean(0)).square().sum(-1).mean().sqrt().clamp_min(.05)
        radius=d.topk(min(6,count-1),largest=False).values[:,-1].clamp(min=.01*ell,max=.3*ell)
        outputs.append((mu,radius,col[ix],ids[ix]))
    return tuple(torch.stack([out[i] for out in outputs]) for i in range(4 if return_source_indices else 3))
