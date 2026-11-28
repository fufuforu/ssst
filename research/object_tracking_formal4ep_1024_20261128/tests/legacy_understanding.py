import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from streaming_v1.losses import dice

def understanding_loss(pred,render,truth,indices,observed_ids,proposal_map=None):
    regions=render['region_mass'][0];device=regions.device
    sem=truth['semantic'][indices];inst=truth['instance'][indices]
    n=pred['class_logits'].shape[1]
    allowed=(sem<20)&((sem<2)|torch.isin(inst,observed_ids))
    gt_ids=[];labels=[];masks=[]
    for iid in observed_ids:
        pixels=(inst==iid)&(sem>=2)&(sem<20)&allowed
        if pixels.any():
            gt_ids.append(int(iid));labels.append(torch.mode(sem[pixels]).values-2);masks.append(pixels.float())
    flat=regions[:,:n].permute(1,0,2,3).reshape(n,regions.shape[0]*regions.shape[-2]*regions.shape[-1])[:,allowed.flatten()].clamp(1e-6,1-1e-6)
    target=torch.stack(masks).flatten(1)[:,allowed.flatten()] if masks else regions.new_empty((0,int(allowed.sum())))
    qi=ki=torch.empty(0,device=device,dtype=torch.long)
    if proposal_map is not None:
        pairs=[(query,gt_ids.index(iid)) for query,iid in proposal_map.items() if iid in gt_ids]
        qi=torch.tensor([q for q,_ in pairs],device=device,dtype=torch.long)
        ki=torch.tensor([j for _,j in pairs],device=device,dtype=torch.long)
    elif n and len(masks) and allowed.any():
        classes=torch.stack(labels)
        with torch.no_grad():
            bce=-torch.log1p(-flat).mean(-1,keepdim=True)-(flat.log()-torch.log1p(-flat))@target.T/max(1,flat.shape[-1])
            cost=2*-pred['p_class'][0,:,classes]+5*bce+5*(1-(2*flat@target.T+1)/(flat.sum(-1,keepdim=True)+target.sum(-1)[None]+1))
            active=pred['active_mask'][0].nonzero().flatten()
            if len(active):
                row,col=linear_sum_assignment(cost[active].float().cpu().numpy())
                qi=active[torch.as_tensor(row,device=device)];ki=torch.as_tensor(col,device=device)
    zero=regions.sum()*0+pred['class_logits'].sum()*0
    classification=masks_loss=zero
    if n:
        label=torch.full((n,),18,device=device,dtype=torch.long)
        if len(qi):label[qi]=torch.stack(labels)[ki]
        weight=regions.new_ones(19);weight[-1]=.1
        classification=F.cross_entropy(pred['class_logits'][0].float(),label,weight=weight)
    if len(qi):masks_loss=F.binary_cross_entropy(flat[qi],target[ki])+dice(flat[qi],target[ki]).mean()
    scores=render['semantic_scores'][0].permute(0,2,3,1)[allowed]
    semantic=F.nll_loss(scores.clamp_min(1e-6).log(),sem[allowed]) if allowed.any() else zero
    stuff=zero
    for cls in (0,1):
        p=regions[:,n+cls][allowed].clamp(1e-6,1-1e-6);y=(sem[allowed]==cls).float()
        if len(p):stuff=stuff+F.binary_cross_entropy(p,y)+dice(p[None],y[None]).mean()
    mapping={int(q):gt_ids[int(j)] for q,j in zip(qi,ki)}
    return 2*classification+5*masks_loss+2*stuff+semantic,mapping,dict(classification=classification.detach(),
                        mask=masks_loss.detach(),semantic=semantic.detach(),stuff=stuff.detach())


