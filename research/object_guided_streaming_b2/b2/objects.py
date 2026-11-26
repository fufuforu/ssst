# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from streaming_v1.layers import Attention
from streaming_v1.objects import PersistentUnderstanding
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


class Understanding(PersistentUnderstanding):
    def __init__(self,c):
        # Reuse the proven semantic GRU, child descriptor, classifier and mask head.
        from types import SimpleNamespace
        super().__init__(SimpleNamespace(semantic_dim=c.semantic_dim,decoder_dim=c.decoder_dim,
                         heads=c.heads,max_object_queries=c.max_objects,identity_dim=c.identity_dim,
                         birth_threshold=c.birth_threshold))
        del self.object_update
        self.cfg=c
        self.refine=CrossRefiner(c.semantic_dim,c.heads)
        self.fusion=nn.GRUCell(c.semantic_dim,c.semantic_dim)
        self.initial=nn.Parameter(torch.randn(1,c.max_objects,c.semantic_dim)*.02)
        nn.init.zeros_(self.birth.weight);nn.init.zeros_(self.birth.bias)

    def empty_objects(self,device):
        c=self.cfg;n=c.max_objects
        return ObjectState(self.initial.to(device),torch.full((1,n),-1,device=device,dtype=torch.long),
                           torch.zeros(1,n,c.identity_dim,device=device),torch.zeros(1,n,device=device),
                           torch.zeros(1,n,device=device,dtype=torch.bool),torch.zeros(1,n,3,device=device),
                           torch.ones(1,n,3,device=device)*.1)

    def candidate_objects(self,semantic,decoded,current,masks,pointmap,mask_scores=None):
        c=self.cfg
        # Mask NMS prevents duplicate candidates from receiving distinct births.
        chosen=[];original=[]
        for i,mask in enumerate(masks):
            mask=mask.bool()
            if int(mask.sum())<c.min_mask_pixels:continue
            if any(float((mask&other).sum()/(mask|other).sum().clamp_min(1))>c.duplicate_mask_iou for other in chosen):continue
            chosen.append(mask);original.append(i)
            if len(chosen)==c.max_objects:break
        candidate,centers,indices=self.current_proposals(current,pointmap.detach(),chosen)
        n=candidate.shape[1]
        evidence=self.semantic_fuse(torch.cat((self.recon(decoded.detach()),semantic.semantic_tokens),-1))
        query=self.refine(candidate,torch.cat((evidence,current.flatten(2).transpose(1,2)),1)) if n else candidate
        logits=self.class_head(self.class_ln(query));prob=logits.softmax(-1)
        ids=F.normalize(self.identity(query),dim=-1)
        active=torch.ones(1,n,device=query.device,dtype=torch.bool)
        source=[original[i] for i in indices]
        confidence=1-prob[...,-1]
        valid_class=(prob.argmax(-1)!=18)&(prob[...,:18].max(-1).values>=c.candidate_class_min)
        confidence=confidence*valid_class
        if mask_scores is not None:
            confidence=confidence*confidence.new_tensor([mask_scores[i] for i in source])[None]
        obj=ObjectState(query,torch.arange(n,device=query.device)[None],ids,confidence,active,
                        centers,centers.new_full(centers.shape,.1))
        return obj,source

    def associate(self,objects,semantic,gs,decoded,spatial):
        c=self.cfg
        recon=self.recon(decoded.detach())
        evidence=self.semantic_fuse(torch.cat((recon,semantic.semantic_tokens),-1))
        child=gs.detach().reshape(1,-1,16,23)
        anchors=spatial.anchor_centers.detach();radii=spatial.anchor_radii.detach().clamp_min(1e-5)
        descriptor=torch.cat(((child[...,:3]-anchors[:,:,None])/radii[:,:,None],
                              (child[...,4:7]/radii[:,:,None]).clamp_min(1e-6).log().clamp(-5,5),
                              child[...,7:11],child[...,3:4],child[...,11:14]*.28209479+.5),-1)
        q=objects.object_queries
        all_queries=torch.cat((q,self.stuff.expand(1,-1,-1)),1)
        mask_features=self.mask_head(all_queries)
        def child_logits(r,e,d,child_embedding,mask):
            emb=child_embedding[None,None].expand(1,r.shape[1],-1,-1)
            feature=e[:,:,None]+self.child_mlp(torch.cat((r[:,:,None].expand(-1,-1,16,-1),d,emb),-1))
            return feature.flatten(1,2)@mask.transpose(1,2)
        pieces=[]
        for begin in range(0,recon.shape[1],c.association_chunk_tokens):
            end=begin+c.association_chunk_tokens
            args=(recon[:,begin:end],evidence[:,begin:end],descriptor[:,begin:end],self.child_index.weight,mask_features)
            if torch.is_grad_enabled() and c.checkpoint_blocks:
                from torch.utils.checkpoint import checkpoint
                pieces.append(checkpoint(child_logits,*args,use_reentrant=False))
            else:pieces.append(child_logits(*args))
        logits=torch.cat(pieces,1)
        enabled=torch.cat((objects.active_mask,objects.active_mask.new_ones(1,2)),1)
        classes=self.class_head(self.class_ln(q));prob=classes.softmax(-1)
        return dict(gaussians=gs,membership=logits.sigmoid()*enabled[:,None],membership_logits=logits,
                    class_logits=classes,p_class=prob,object_ids=objects.object_ids,active_mask=objects.active_mask,
                    identity_embeddings=F.normalize(self.identity(q),dim=-1))

    def match_and_fuse(self,old,candidate,history_prediction,history_mass):
        c=self.cfg;device=old.object_queries.device
        q=candidate.object_queries;n=q.shape[1]
        oldq=old.object_queries
        cid=F.normalize(self.identity(q),dim=-1);hid=F.normalize(self.identity(oldq),dim=-1)
        cc=self.class_head(self.class_ln(q)).softmax(-1)
        hc=self.class_head(self.class_ln(oldq)).softmax(-1)
        distance=torch.cdist(candidate.centers.float(),old.centers.float())
        semantic=cc@hc.transpose(1,2)
        cos=cid@hid.transpose(1,2)
        logits=self.affinity(torch.stack((cos,distance/(old.scales.mean(-1)[:,None].clamp_min(.05)+.05),
                                        semantic,old.object_confidence[:,None].expand(-1,n,-1)),-1)).squeeze(-1)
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
            probability=combined.softmax(-1)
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
                            kind=kind,reliable=reliable,visible_history=visible,overflow=overflow,
                            candidate_identity=cid,history_identity=hid)
