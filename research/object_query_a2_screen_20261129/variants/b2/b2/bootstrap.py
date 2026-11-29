"""Training-only GT-derived proposal labels; never changes predicted scene state."""
import torch
from torch.nn import functional as F


def schedule_weight(update,total,c):
    if total<=0 or not 0<=c.bootstrap_hold_fraction<c.bootstrap_end_fraction<=1:
        raise ValueError('Invalid bootstrap phase schedule')
    progress=update/total
    if progress<c.bootstrap_hold_fraction:return 1.
    if progress>=c.bootstrap_end_fraction:return 0.
    return (c.bootstrap_end_fraction-progress)/(c.bootstrap_end_fraction-c.bootstrap_hold_fraction)


@torch.no_grad()
def proposal_labels(masks,indices,semantic,instance,c):
    """Partial SAM masks may label an instance; mixed/duplicate masks are ignored.

    Returns one representative proposal per GT ID, chosen by IoU. Confidence of
    the learned classifier/matcher is deliberately not part of label validity.
    """
    candidates=[]
    valid=(semantic>=0)&(semantic<20)
    for query,source in enumerate(indices):
        mask=masks[source].to(device=instance.device,dtype=torch.bool)
        area=int(mask.sum());known=int((mask&valid).sum())
        if area<c.bootstrap_min_pixels or known/max(area,1)<c.bootstrap_valid_fraction:continue
        pixels=mask&valid&(semantic>=2)&(instance>0)
        if not pixels.any():continue
        ids,counts=instance[pixels].unique(return_counts=True)
        best=int(counts.argmax());iid=int(ids[best]);intersection=int(counts[best])
        gt=(instance==iid)&valid&(semantic>=2)
        purity=intersection/max(known,1);coverage=intersection/max(int(gt.sum()),1)
        iou=intersection/max(int((mask|gt).sum()),1)
        if purity<c.bootstrap_purity or coverage<c.bootstrap_coverage:continue
        cls=int(torch.mode(semantic[gt]).values)-2
        candidates.append((iou,query,iid,cls,purity,coverage))
    selected={};seen=set()
    for iou,query,iid,cls,purity,coverage in sorted(candidates,key=lambda row:(-row[0],row[1])):
        if iid in seen:continue
        selected[query]=dict(instance_id=iid,category=cls,iou=iou,purity=purity,coverage=coverage)
        seen.add(iid)
    return selected


def score_pairs(module,current,history):
    """The same learned features and affinity used by inference matching."""
    q=current.object_queries;oldq=history.object_queries
    cid=F.normalize(module.identity(q),dim=-1);hid=F.normalize(module.identity(oldq),dim=-1)
    cc=module.class_head(module.class_ln(q)).softmax(-1)
    hc=module.class_head(module.class_ln(oldq)).softmax(-1)
    distance=torch.cdist(current.centers.float(),history.centers.float())
    semantic=cc@hc.transpose(1,2);cos=cid@hid.transpose(1,2)
    logits=module.affinity(torch.stack((cos,distance/(history.scales.mean(-1)[:,None].clamp_min(.05)+.05),
                                      semantic,history.object_confidence[:,None].expand(-1,q.shape[1],-1)),-1)).squeeze(-1)
    return logits,distance,cid,hid


def supervision(module,out,labels,bank,seen_before,truth,c):
    # Production forward runs in BF16, while sequence_loss runs outside AMP.
    # Keep this small loss-only branch in FP32; casts retain BPTT gradients.
    with torch.autocast(out['candidate_objects'].object_queries.device.type,enabled=False):
        return _supervision_fp32(module,out,labels,bank,seen_before,truth,c)


def _supervision_fp32(module,out,labels,bank,seen_before,truth,c):
    """Historical proposal bank is loss-only and discarded after the sequence.

    It includes reliable proposals from all earlier observed frames, even when
    inference failed to birth/retain their persistent queries. The latter case
    is reported as missing predicted history, never a positive true birth.
    """
    from streaming_v1.state import ObjectState
    current=out['candidate_objects'].map(lambda value:value.float() if value.is_floating_point() else value)
    q=current.object_queries
    zero=q.sum()*0+module.birth(q).sum()*0
    matching=[];fusion=[];pairs=0;new=0;missing=0
    old_ids=sorted(bank)
    history=None
    if old_ids:
        def stack(key):return torch.stack([bank[i][key] for i in old_ids])[None]
        oldq=stack('query');centers=stack('center');scales=stack('scale')
        history=ObjectState(oldq,torch.tensor(old_ids,device=q.device)[None],module.identity(oldq),
                  oldq.new_ones(1,len(old_ids)),torch.ones(1,len(old_ids),device=q.device,dtype=torch.bool),centers,scales)
        affinity,_,_,_=score_pairs(module,current,history)
    birth=module.birth(q)[0,:,0]
    for index,label in labels.items():
        iid=label['instance_id']
        if iid in bank:
            target=old_ids.index(iid)
            combined=torch.cat((affinity[0,index],birth[index:index+1]),0)
            matching.append(F.cross_entropy(combined[None].float(),torch.tensor([target],device=q.device)))
            matching.append(F.binary_cross_entropy_with_logits(birth[index].float(),birth.new_zeros(())))
            fused=module.fusion(q[0,index],bank[iid]['query'])
            # A direct object classification task trains Fusion before inference
            # routes any pairs through it. It is auxiliary, not a forced state.
            fusion.append(F.cross_entropy(module.class_head(module.class_ln(fused))[None].float(),
                          torch.tensor([label['category']],device=q.device)))
            pairs+=1
        elif iid not in seen_before:
            if history is not None:
                combined=torch.cat((affinity[0,index],birth[index:index+1]),0)
                matching.append(F.cross_entropy(combined[None].float(),torch.tensor([len(old_ids)],device=q.device)))
            matching.append(F.binary_cross_entropy_with_logits(birth[index].float(),birth.new_ones(())))
            new+=1
        else:missing+=1
    # Ignore uncertain/mixed/duplicate proposals rather than treating them as
    # either positive new objects or confidently labeled background.
    for index,label in labels.items():
        iid=label['instance_id']
        bank[iid]=dict(query=q[0,index],center=current.centers[0,index],scale=current.scales[0,index])
    return (torch.stack(matching).mean() if matching else zero,
            torch.stack(fusion).mean() if fusion else zero,
            dict(valid_labels=len(labels),positive_pairs=pairs,true_new_labels=new,missing_label_history=missing))
