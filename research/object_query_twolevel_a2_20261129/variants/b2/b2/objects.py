import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from streaming_v1.layers import Attention
from screen.a2_understanding import Base
from streaming_v1.state import ObjectState


class CrossRefiner(nn.Module):
    """Object queries read evidence; no global object-query self-attention."""
    def __init__(self,d,heads):
        super().__init__();self.nq=nn.LayerNorm(d);self.nk=nn.LayerNorm(d)
        self.cross=Attention(d,heads);self.norm=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,q,context):
        q=q+self.cross(self.nq(q),self.nk(context))
        return q+self.ff(self.norm(q))


class Understanding(Base):
    def __init__(self,c):
        super().__init__(c)
        self.cfg=c
        self.refine=CrossRefiner(c.semantic_dim,c.heads)
        self.fusion=nn.GRUCell(c.semantic_dim,c.semantic_dim)
        self.initial=nn.Parameter(torch.randn(1,c.max_objects,c.semantic_dim)*.02)
        self.detection=nn.Linear(c.semantic_dim,1)
        nn.init.zeros_(self.detection.weight);nn.init.constant_(self.detection.bias,1.)
        self.visible=nn.Linear(c.semantic_dim,1)
        nn.init.zeros_(self.birth.weight);nn.init.zeros_(self.birth.bias)

    def empty_objects(self,device):
        c=self.cfg;n=c.max_objects
        return ObjectState(self.initial.to(device),torch.full((1,n),-1,device=device,dtype=torch.long),
                           torch.zeros(1,n,c.identity_dim,device=device),torch.zeros(1,n,device=device),
                           torch.zeros(1,n,device=device,dtype=torch.bool),torch.zeros(1,n,3,device=device),
                           torch.ones(1,n,3,device=device)*.1)

    def candidate_objects(self,frame):
        objects,masks=self.current_proposals(frame)
        q=self.refine(objects.object_queries,frame['semantic'].flatten(2).transpose(1,2)) if objects.object_queries.shape[1] else objects.object_queries
        objects=ObjectState(q,objects.object_ids,F.normalize(self.identity(q),dim=-1),self.detection(q).sigmoid().squeeze(-1),
            objects.active_mask,objects.centers,objects.scales)
        return objects,masks

    def match_and_fuse(self,old,candidate,history_prediction,history_mass):
        c=self.cfg;device=old.object_queries.device
        q=candidate.object_queries;n=q.shape[1]
        oldq=old.object_queries
        from .bootstrap import score_pairs
        logits,distance,cid,hid=score_pairs(self,candidate,old)
        logits=logits.masked_fill(~old.active_mask[:,None],-1e4)
        # Hard spatial gating affects forward selection only. Matching CE uses
        # learned logits so a poor early pose does not erase its training signal.
        selection_logits=logits.masked_fill(distance>c.match_max_distance,-1e4)
        birth=self.birth(q).squeeze(-1)
        combined=torch.cat((logits,birth[...,None]),-1)
        mapping=torch.full((n,),-1,device=device,dtype=torch.long)
        kind=torch.full((n,),3,device=device,dtype=torch.long)
        reliable=(candidate.object_confidence[0]>=c.birth_threshold)
        active_ids=old.active_mask[0].nonzero().flatten()
        if n and len(active_ids):
            birth_matrix=torch.full((n,n),-1e4,device=device)
            birth_matrix.fill_diagonal_(0);birth_matrix+=torch.diag(birth[0])
            score=torch.cat((selection_logits[0,:,active_ids],birth_matrix),-1)
            rows,cols=linear_sum_assignment(-score.detach().float().cpu().numpy())
            probability=torch.cat((selection_logits,birth[...,None]),-1).softmax(-1)
            for row,col in zip(rows,cols):
                if col<len(active_ids):
                    slot=active_ids[col]
                    if reliable[row] and probability[0,row,slot]>=c.match_probability and distance[0,row,slot]<=c.match_max_distance:
                        mapping[row]=slot;kind[row]=0
        active=old.active_mask.clone();ids=old.object_ids.clone()
        free=(~active[0]).nonzero().flatten().tolist();overflow=0
        # An uncertain rejected existing match is not forced into a new birth:
        # the learned birth choice must beat all existing-object choices.
        for i in range(n):
            birth_choice=not len(active_ids) or bool(birth[0,i]>selection_logits[0,i,active_ids].max())
            if mapping[i]<0 and reliable[i] and birth_choice and birth[0,i].sigmoid()>=c.birth_threshold:
                if free:
                    slot=free.pop(0);mapping[i]=slot;kind[i]=1;active[0,slot]=True;ids[0,slot]=slot
                else:overflow+=1
        queries=oldq.clone();centers=old.centers.clone();scales=old.scales.clone()
        confidence=old.object_confidence.clone()
        for i in (mapping>=0).nonzero().flatten().tolist():
            slot=int(mapping[i])
            queries[0,slot]=self.fusion(q[0,i],oldq[0,slot]) if kind[i]==0 else q[0,i]
            centers[0,slot]=candidate.centers[0,i];scales[0,slot]=candidate.scales[0,i]
            confidence[0,slot]=candidate.object_confidence[0,i]
        objects=ObjectState(queries,ids,F.normalize(self.identity(queries),dim=-1),confidence,active,centers,scales)
        visible=torch.zeros_like(old.active_mask)
        if history_prediction is not None:
            contribution=history_mass.flatten()
            strength=(history_prediction['membership'][0,:,:c.max_objects].detach()*contribution[:,None]).sum(0)
            visible[0]=old.active_mask[0]&(strength>c.object_visibility_mass)
        return objects,dict(logits=combined,birth_logits=birth,candidate_to_persistent=mapping,
                            visibility_logits=self.visible(old.object_queries).squeeze(-1),
                            kind=kind,reliable=reliable,visible_history=visible,overflow=overflow,
                            candidate_identity=cid,history_identity=hid)
