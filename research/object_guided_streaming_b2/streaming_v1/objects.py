# SPDX-License-Identifier: Apache-2.0
import math
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from .layers import Block, project_points
from .state import ObjectState, SemanticState


class PersistentUnderstanding(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;s=c.semantic_dim
        self.recon=nn.Sequential(nn.LayerNorm(c.decoder_dim),nn.Linear(c.decoder_dim,s))
        self.semantic_update=nn.GRUCell(s,s)
        self.object_update=Block(s,c.heads)
        self.proposal=nn.Sequential(nn.Linear(s+3,s),nn.GELU(),nn.Linear(s,s))
        self.identity=nn.Linear(s,c.identity_dim)
        self.affinity=nn.Sequential(nn.Linear(4,32),nn.GELU(),nn.Linear(32,1))
        self.birth=nn.Linear(s,1)
        self.class_ln=nn.LayerNorm(s);self.class_head=nn.Linear(s,19)
        self.mask_head=nn.Sequential(nn.Linear(s,s),nn.GELU(),nn.Linear(s,s))
        self.stuff=nn.Parameter(torch.randn(1,2,s)*.02)
        self.child_index=nn.Embedding(16,16)
        self.child_mlp=nn.Sequential(nn.Linear(s+14+16,s),nn.GELU(),nn.Linear(s,s))
        self.semantic_fuse=nn.Linear(2*s,s)
        self.native_child=None

    def current_proposals(self,features,pointmap,masks):
        """Current SAM masks only; masks are not kept in SceneState."""
        h,w=pointmap.shape[1:3]
        grid=F.interpolate(features,size=(h,w),mode='bilinear',align_corners=False)[0]
        values=[];centers=[];indices=[]
        for index,mask in enumerate(masks[:self.c.max_object_queries]):
            mask=mask.to(device=grid.device,dtype=torch.bool)
            if mask.shape!=(h,w):raise ValueError('SAM mask and RGB resolution mismatch')
            valid=mask&torch.isfinite(pointmap[0]).all(-1)
            if valid.sum()<4:continue
            center=pointmap[0][valid].mean(0)
            values.append(self.proposal(torch.cat((grid[:,valid].mean(-1),center),-1)))
            centers.append(center);indices.append(index)
        if not values:
            return grid.new_empty((1,0,self.c.semantic_dim)),grid.new_empty((1,0,3)),indices
        return torch.stack(values)[None],torch.stack(centers)[None],indices

    def update_semantics(self,old,new_count,gs,token_features,current,pose,k,renderer):
        c=self.c;m=token_features.shape[1];s=c.semantic_dim
        prior=torch.cat((old.semantic_tokens,current.new_zeros(1,new_count,s)),1)
        conf=torch.cat((old.semantic_confidence,current.new_zeros(1,new_count,1)),1)
        # Renderer transpose reuses exact baseline rasterizer adjoint, no GT camera.
        evidence,mass=renderer.lift(current,gs.detach(),pose.detach(),k.detach())
        evidence=evidence.reshape(1,m,16,s).mean(2);mass=mass.reshape(1,m,16,1).sum(2)
        observed=mass>1e-6
        proposal=self.semantic_update(evidence.flatten(0,1).float(),prior.flatten(0,1).float()).reshape(1,m,s)
        updated=torch.where(observed,proposal,prior.float())
        confidence=conf+mass/(mass+1)
        return SemanticState(updated,confidence,observed[...,0]|torch.cat((old.semantic_validity,observed.new_zeros(1,new_count)),1))

    def forward(self,old,semantic,gs,decoded,spatial,current,pose,k,masks,pointmap):
        c=self.c;s=c.semantic_dim;n=c.max_object_queries
        anchors=spatial.anchor_centers.detach();radii=spatial.anchor_radii.detach()
        recon=self.recon(decoded.detach())
        evidence=self.semantic_fuse(torch.cat((recon,semantic.semantic_tokens),-1))
        queries=old.object_queries
        # All fixed slots are updated; inactive slots can acquire object content.
        queries=self.object_update(queries,torch.cat((evidence,current.flatten(2).transpose(1,2)),1))
        candidate,centers,mask_indices=self.current_proposals(current,pointmap.detach(),masks)
        ids=F.normalize(self.identity(queries),dim=-1)
        cid=F.normalize(self.identity(candidate),dim=-1)
        classes=self.class_head(self.class_ln(queries))
        candidate_class=self.class_head(self.class_ln(candidate))
        qcount=candidate.shape[1]
        cos=cid@ids.transpose(1,2)
        distance=torch.cdist(centers.float(),old.centers.float())
        scale=old.scales.mean(-1).clamp_min(.05)
        same=candidate_class.softmax(-1)@classes.softmax(-1).transpose(1,2)
        logits=self.affinity(torch.stack((cos,distance/(scale[:,None]+.05),same,
            old.object_confidence[:,None].expand(-1,qcount,-1)),-1)).squeeze(-1)
        logits=logits.masked_fill(~old.active_mask[:,None],-1e4)
        birth_logits=self.birth(candidate).squeeze(-1)
        mapping=torch.full((qcount,),-1,device=queries.device,dtype=torch.long)
        active=old.active_mask.clone();object_ids=old.object_ids.clone()
        active_ids=old.active_mask[0].nonzero().flatten()
        if qcount and len(active_ids):
            # Include one independent birth choice per candidate; learned heads
            # have direct training losses below, Hungarian is inference selection.
            score=logits[0,:,active_ids]
            birth=torch.diag_embed(birth_logits[0])+torch.full((qcount,qcount),-1e4,device=score.device).fill_diagonal_(0)
            matrix=torch.cat((score,birth),-1)
            row,col=linear_sum_assignment(-matrix.detach().float().cpu().numpy())
            for r,j in zip(row,col):
                if j<len(active_ids):mapping[int(r)]=active_ids[int(j)]
        free=(~active[0]).nonzero().flatten().tolist();births=[]
        for i in range(qcount):
            if mapping[i]<0 and torch.sigmoid(birth_logits[0,i]).detach()>=c.birth_threshold and free:
                slot=free.pop(0);mapping[i]=slot;active[0,slot]=True;births.append(i)
                object_ids[0,slot]=slot
        # Functional copy/index updates preserve BPTT for existing and born queries.
        selected=(mapping>=0).nonzero().flatten()
        if len(selected):
            queries=queries.clone()
            queries[0,mapping[selected]]=(queries[0,mapping[selected]]+candidate[0,selected])*.5
        ids=F.normalize(self.identity(queries),dim=-1)
        classes=self.class_head(self.class_ln(queries))
        probability=classes.softmax(-1)
        geometry_weight=(F.normalize(queries,dim=-1)@F.normalize(evidence,dim=-1).transpose(1,2)).softmax(-1)
        object_centers=geometry_weight@anchors
        variance=torch.einsum('bqm,bqmd->bqd',geometry_weight,(anchors[:,None]-object_centers[:,:,None]).square())
        object_scale=(variance+.0025).sqrt()
        updated=ObjectState(queries,object_ids,ids,(1-probability[...,-1])*active,active,object_centers,object_scale)
        child=gs.detach().reshape(1,-1,16,23)
        descriptor=torch.cat(((child[...,:3]-anchors[:,:,None])/radii[:,:,None].clamp_min(1e-5),
            (child[...,4:7]/radii[:,:,None].clamp_min(1e-5)).clamp_min(1e-6).log().clamp(-5,5),
            child[...,7:11],child[...,3:4],child[...,11:14]*.28209479+.5),-1)
        emb=self.child_index.weight[None,None].expand(1,child.shape[1],-1,-1)
        feature=evidence[:,:,None]+self.child_mlp(torch.cat((recon[:,:,None].expand(-1,-1,16,-1),descriptor,emb),-1))
        all_queries=torch.cat((queries,self.stuff.expand(1,-1,-1)),1)
        membership_logits=feature.flatten(1,2)@self.mask_head(all_queries).transpose(1,2)
        enabled=torch.cat((active,active.new_ones(1,2)),1)
        membership=membership_logits.sigmoid()*enabled[:,None]
        return updated,dict(membership=membership,membership_logits=membership_logits,
            class_logits=classes,p_class=probability,child_features=feature.flatten(1,2),
            association_logits=logits,birth_logits=birth_logits,candidate_identity=cid,
            candidate_classes=candidate_class,candidate_centers=centers,candidate_queries=candidate,
            candidate_mask_indices=mask_indices,candidate_to_slot=mapping,birth_candidate_indices=births,
            object_ids=object_ids,active_mask=active,identity_embeddings=ids)
