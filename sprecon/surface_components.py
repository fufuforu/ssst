"""Input-only connected supports and explicit per-child surface ownership (B3).

This is a distance-connectivity heuristic, not a plane/curve semantic classifier.
No component is removed or merged to fit a fixed maximum: K<=16 components fit
within the existing 64 children. Padding is excluded from graph and allocation.
"""
import math
import time
import torch
from sprecon.model import LocalCenters


@torch.no_grad()
def partition(support, mask, children=64, jump=2.5):
    points=support.detach().float()
    k=points.shape[-2]
    if not 0<k<=children:raise ValueError('Require 0 < support K <= child budget')
    if not torch.isfinite(points[mask]).all():raise ValueError('Nonfinite valid support')
    points=points.masked_fill(~mask[...,None],0)
    distance=torch.cdist(points,points,compute_mode='donot_use_mm_for_euclid_dist')
    valid=mask[..., :,None]&mask[...,None,:]
    positive=valid&(distance>1e-6)
    spacing=distance.masked_fill(~positive,torch.inf).amin(-1)
    spacing=torch.where(torch.isfinite(spacing),spacing,torch.zeros_like(spacing))
    threshold=jump*torch.minimum(spacing[..., :,None],spacing[...,None,:])
    edges=valid&((distance<=threshold)|(distance<=1e-6))
    ids=torch.arange(k,device=points.device).expand(mask.shape)
    labels=ids.masked_fill(~mask,k)
    for _ in range(k):
        labels=labels[...,None,:].expand(*edges.shape).masked_fill(~edges,k).amin(-1)
    membership=(labels[..., :,None]==ids[...,None,:])&mask[..., :,None]
    counts=membership.sum(-2)
    active=counts>0
    number=active.sum(-1)
    weights=counts.float().sqrt()
    ideal=(children-number)[...,None]*weights/weights.sum(-1,keepdim=True).clamp_min(1)
    extra=ideal.floor().long()
    remainder=children-number-extra.sum(-1)
    order=(ideal-extra).masked_fill(~active,-1).argsort(dim=-1,descending=True,stable=True)
    ranks=order.argsort(dim=-1,stable=True)
    quotas=active.long()+extra+((ranks<remainder[...,None])&active)
    quotas[...,0]=torch.where(number==0,torch.full_like(number,children),quotas[...,0])
    end=quotas.cumsum(-1)
    child=torch.arange(children,device=points.device)
    owner=(child>=end[..., :,None]).sum(-2).clamp_max(k-1)
    allowed=(owner[..., :,None]==labels[...,None,:])&mask[...,None,:]
    # Empty inputs use a masked synthetic first slot solely to keep softmax finite;
    # final centers take the explicitly bounded fallback below.
    empty=~mask.any(-1)
    allowed[...,0]|=empty[...,None]
    count=allowed.sum(-1)
    means=torch.einsum('...jk,...kc->...jc',allowed.float(),points)/count.clamp_min(1)[...,None]
    extent=(points[...,None,:,:]-means[..., :,None,:]).norm(dim=-1).masked_fill(~allowed,0).amax(-1)
    cross=valid&(labels[..., :,None]!=labels[...,None,:])
    point_gap=distance.masked_fill(~cross,torch.inf).amin(-1)
    gap=point_gap[...,None,:].expand_as(allowed).masked_fill(~allowed,torch.inf).amin(-1)
    # Children cycle through component points as spatial roles. This is a logit
    # prior, not 64 forced duplicates of the observed point locations.
    start=end-quotas
    offset=child-start.gather(-1,owner)
    role=offset.remainder(count.clamp_min(1))
    point_rank=allowed.long().cumsum(-1)-1
    seed_index=((point_rank==role[...,None])&allowed).long().argmax(-1)
    seeds=torch.gather(points,-2,seed_index[...,None].expand(*seed_index.shape,3))
    return dict(labels=labels,owner=owner,allowed=allowed,quotas=quotas,
                component_count=number,count=count,extent=extent,gap=gap,seeds=seeds,empty=empty)


class SurfaceCenters(LocalCenters):
    """Same learned parameter shapes and initialization as B2; distinct masks."""
    def forward(self,tokens,raw,anchor,radius,support,features,sp_query,mask,confidence):
        if self.profile:
            torch.cuda.synchronize();tick=time.perf_counter()
        plan=partition(support,mask,self.child_count)
        allowed=plan['allowed']
        safe_support=support.masked_fill(~mask[...,None],0)
        safe_features=features.masked_fill(~mask[...,None],0)
        delta=safe_support-anchor[:,:,None]
        q=self.query(tokens).reshape(*tokens.shape[:2],self.child_count,self.rank)
        q=q+self.structure(sp_query)[:,:,None]
        key=self.key(torch.cat((safe_features,delta/radius[:,:,None,None].clamp_min(1e-6)),-1))
        logits=torch.einsum('bnjr,bnkr->bnjk',q,key)/math.sqrt(self.rank)
        extent=plan['extent'].clamp_min(.1*radius[:,:,None]).minimum(2*radius[:,:,None])
        seed_dist=(safe_support[:,:,None]-plan['seeds'][:,:,:,None]).square().sum(-1)
        logits=logits-2*seed_dist/extent.square().clamp_min(1e-12)[...,None]
        weights=logits.masked_fill(~allowed,-torch.inf).softmax(-1)
        barycenter=torch.einsum('bnjk,bnkc->bnjc',weights,safe_support)
        conf=torch.einsum('bnjk,bnk->bnj',allowed.float(),confidence.masked_fill(~mask,0))/plan['count'].clamp_min(1)
        reliability=(plan['count'].float()/8).clamp(max=1)*conf
        limit=extent*(1-.75*reliability)
        # Bound Euclidean residual to 20% of the nearest cross-component point
        # gap; division by sqrt(3) accounts for three tanh-bounded coordinates.
        limit=limit.minimum(.2*plan['gap']/math.sqrt(3))
        residual=limit[...,None]*raw.float().tanh()
        centers=barycenter+residual
        fallback=(mask.sum(-1)<3)|((safe_support-anchor[:,:,None]).norm(dim=-1).masked_fill(~mask,0).amax(-1)<1e-6)
        controlled=anchor[:,:,None]+2*radius[:,:,None,None]*raw.float().tanh()
        centers=torch.where(fallback[:,:,None,None],controlled,centers)
        self.last=dict(weights=weights.detach(),barycenter=barycenter.detach(),residual=residual.detach(),
            limit=limit.detach(),reliability=reliability.detach(),fallback=fallback.detach(),
            centers=centers.detach(),support=support.detach(),mask=mask.detach(),
            **{name:value.detach() for name,value in plan.items()})
        if self.profile:
            torch.cuda.synchronize();self.timings.append(time.perf_counter()-tick)
        return centers
