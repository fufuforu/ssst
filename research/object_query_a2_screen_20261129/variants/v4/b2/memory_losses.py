"""Exact all-pixel understanding objective with bounded matching temporaries."""
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint


def _views(render):
    if isinstance(render,list):
        return [(r['region_mass'][0,0],r['semantic_scores'][0,0]) for r in render]
    return list(zip(render['region_mass'][0],render['semantic_scores'][0]))


def _mask_stats(p,y):
    p=p.clamp(1e-6,1-1e-6)
    return F.binary_cross_entropy(p,y,reduction='sum'),(p*y).sum(-1),p.sum(-1),y.sum(-1)


def _semantic_sum(scores,label):
    return F.nll_loss(scores.clamp_min(1e-6).log(),label,reduction='sum')


def understanding_loss(pred,render,truth,indices,observed_ids,proposal_map=None,
                       pixel_chunk=8192,query_chunk=16,checkpoint_loss=True,baseline=False,known_labels=None,target_ids=None):
    views=_views(render);regions=views[0][0];device=regions.device
    n=pred['class_logits'].shape[1]
    sem=truth['semantic'][indices];inst=truth['instance'][indices]
    allowed=(sem<20)&((sem<2)|torch.isin(inst,observed_ids))
    gt_ids=[];labels=[];masks=[]
    for iid in observed_ids:
        if target_ids is not None and int(iid) not in target_ids:continue
        pixels=(inst==iid)&(sem>=2)&(sem<20)&allowed
        if pixels.any():
            gt_ids.append(int(iid));labels.append(torch.mode(sem[pixels]).values-2);masks.append(pixels)
    # Keep boolean targets per view; no query-by-all-views flattened copies.
    qi=ki=torch.empty(0,device=device,dtype=torch.long)
    count=int(allowed.sum())
    if proposal_map is not None:
        pairs=[(q,gt_ids.index(iid)) for q,iid in proposal_map.items() if iid in gt_ids]
        qi=torch.tensor([q for q,_ in pairs],device=device,dtype=torch.long)
        ki=torch.tensor([j for _,j in pairs],device=device,dtype=torch.long)
    elif n and masks and count:
        active=pred['active_mask'][0].nonzero().flatten()
        if len(active):
            with torch.no_grad():
                bce=regions.new_zeros((len(active),len(masks)))
                inter=torch.zeros_like(bce);psum=regions.new_zeros(len(active));ysum=regions.new_zeros(len(masks))
                for v,(mass,_) in enumerate(views):
                    valid=allowed[v].flatten().nonzero().flatten()
                    target=torch.stack([m[v].flatten() for m in masks])
                    for begin in range(0,len(valid),pixel_chunk):
                        pix=valid[begin:begin+pixel_chunk];y=target[:,pix].float()
                        ysum+=y.sum(-1)
                        for qstart in range(0,len(active),query_chunk):
                            slots=active[qstart:qstart+query_chunk]
                            p=mass[:n].flatten(1)[slots[:,None],pix[None]].clamp(1e-6,1-1e-6)
                            end=qstart+len(slots);neg=torch.log1p(-p)
                            bce[qstart:end]+=-neg.sum(-1,keepdim=True)-(p.log()-neg)@y.T
                            inter[qstart:end]+=p@y.T;psum[qstart:end]+=p.sum(-1)
                classes=torch.stack(labels)
                cost=2*-pred['p_class'][0,active[:,None],classes[None]]+5*bce/count
                cost+=5*(1-(2*inter+1)/(psum[:,None]+ysum[None]+1))
                row,col=linear_sum_assignment(cost.float().cpu().numpy())
                qi=active[torch.as_tensor(row,device=device)];ki=torch.as_tensor(col,device=device)
    zero=regions.sum()*0+pred['class_logits'].sum()*0
    classification=zero
    if n:
        label=torch.full((n,),18,device=device,dtype=torch.long)
        if known_labels:
            for q,category in known_labels.items():label[q]=category
        if len(qi):label[qi]=torch.stack(labels)[ki]
        weight=regions.new_ones(19);weight[-1]=.1
        classification=F.cross_entropy(pred['class_logits'][0].float(),label,weight=weight)
        if baseline and proposal_map is not None and not known_labels:
            per_query=F.cross_entropy(pred['class_logits'][0].float(),label,reduction='none')
            negative=torch.ones(n,device=device,dtype=torch.bool);negative[qi]=False
            groups=len(ki.unique())
            positive=instance_mean(per_query[qi],ki)*groups if len(qi) else zero
            background=.1*per_query[negative].mean() if negative.any() else zero
            classification=(positive+background)/max(groups+(.1 if negative.any() else 0.),1e-6)
    bce=regions.new_zeros(len(qi));inter=regions.new_zeros(len(qi));psum=torch.zeros_like(inter);ysum=torch.zeros_like(inter)
    semantic=zero;stuff_bce=[zero,zero]
    si=[zero,zero];sp=[zero,zero];sy=[zero,zero]
    def run(fn,*args):
        if checkpoint_loss and torch.is_grad_enabled() and any(x.requires_grad for x in args):
            return checkpoint(fn,*args,use_reentrant=False)
        return fn(*args)
    for v,(mass,scores) in enumerate(views):
        valid=allowed[v].flatten().nonzero().flatten()
        for begin in range(0,len(valid),pixel_chunk):
            pix=valid[begin:begin+pixel_chunk]
            if len(qi):
                p=mass[:n].flatten(1)[qi[:,None],pix[None]]
                y=torch.stack([masks[int(j)][v].flatten()[pix] for j in ki]).float()
                value,i,pv,yv=run(_mask_stats_per_query,p,y)
                bce=bce+value;inter=inter+i;psum=psum+pv;ysum=ysum+yv
            label=sem[v].flatten()[pix]
            semantic=semantic+run(_semantic_sum,scores.flatten(1)[:,pix].T,label)
            for cls in (0,1):
                p=mass[n+cls].flatten()[pix][None];y=(label==cls).float()[None]
                value,i,pv,yv=run(_mask_stats,p,y)
                stuff_bce[cls]=stuff_bce[cls]+value
                si[cls]=si[cls]+i.sum();sp[cls]=sp[cls]+pv.sum();sy[cls]=sy[cls]+yv.sum()
    masks_loss=zero
    if len(qi) and count:
        values=bce/count+1-(2*inter+1)/(psum+ysum+1)
        masks_loss=instance_mean(values,ki) if baseline and proposal_map is not None else values.mean()
    stuff=zero
    if count:
        semantic=semantic/count
        for cls in (0,1):stuff=stuff+stuff_bce[cls]/count+1-(2*si[cls]+1)/(sp[cls]+sy[cls]+1)
    mapping={int(q):gt_ids[int(j)] for q,j in zip(qi,ki)}
    objective=2*classification+5*masks_loss+(2.5 if baseline else 2)*stuff
    if not baseline:objective=objective+semantic
    return objective,mapping,dict(
        classification=classification.detach(),mask=masks_loss.detach(),semantic=semantic.detach(),stuff=stuff.detach())


def instance_mean(values,ids):
    unique,inverse=torch.unique(ids,sorted=True,return_inverse=True)
    sums=values.new_zeros(len(unique)).index_add(0,inverse,values)
    return (sums/torch.bincount(inverse,minlength=len(unique)).to(values.dtype)).mean()


def _mask_stats_per_query(p,y):
    p=p.clamp(1e-6,1-1e-6)
    return F.binary_cross_entropy(p,y,reduction='none').sum(-1),(p*y).sum(-1),p.sum(-1),y.sum(-1)
