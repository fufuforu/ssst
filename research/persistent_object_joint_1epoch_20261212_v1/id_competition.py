"""Bounded convergence of predicted-ID competition after pixel reassembly."""
import torch
from streamid.rendering import assemble

@torch.no_grad()
def resolve(masks,alpha,p,thing,stuff,eligible,scores,proposal,association_confidence):
    eligible=eligible.clone();proposal=proposal.clone();classes=p.argmax(-1)
    binary=masks[0]>=.5;duplicates=splits=0
    local=assemble(masks,alpha,p,thing,stuff,eligible)
    # Every nontrivial round removes at least one eligible stable claim, either
    # by suppression or by making a disjoint contender NEW. No claim is added.
    # Thus at most Q nontrivial rounds, independent of GT or Hungarian matching.
    for round_index in range(len(proposal)+1):
        candidates=local['kept'];groups=[]
        for word in proposal[candidates&(proposal>=0)].unique().tolist():
            group=(candidates&(proposal==word)).nonzero().flatten()
            if len(group)>1:groups.append(group)
        if not groups:return local,eligible,proposal,duplicates,splits,round_index
        before=int((eligible&(proposal>=0)).sum())
        for group in groups:
            duplicates+=len(group)-1
            weights=scores[group]*association_confidence[group].clamp_min(1e-6)
            winner=int(group[weights.argmax()])
            for q in group.tolist():
                if q==winner:continue
                iou=(binary[q]&binary[winner]).sum()/(binary[q]|binary[winner]).sum().clamp_min(1)
                if int(classes[q])==int(classes[winner]) and float(iou)>=.3:eligible[q]=False
                else:proposal[q]=-1;splits+=1
        if int((eligible&(proposal>=0)).sum())>=before:raise AssertionError('ID competition did not progress')
        local=assemble(masks,alpha,p,thing,stuff,eligible)
    raise AssertionError('ID competition exceeded finite candidate bound')
