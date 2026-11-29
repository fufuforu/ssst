"""Unified object propagation. No GT, affinity matching, assignment solver or object GRU."""
import torch
from torch import nn
from torch.nn import functional as F
from streaming_v1.objects import PersistentUnderstanding
from streaming_v1.state import ObjectState


class Understanding(PersistentUnderstanding):
    def __init__(self,c):
        from types import SimpleNamespace
        super().__init__(SimpleNamespace(semantic_dim=c.semantic_dim,decoder_dim=c.decoder_dim,
                         heads=c.heads,max_object_queries=c.max_objects,identity_dim=c.identity_dim,
                         birth_threshold=c.birth_threshold))
        del self.object_update,self.affinity
        self.cfg=c
        self.object_decoder=nn.ModuleList([nn.TransformerDecoderLayer(c.semantic_dim,c.heads,
            dim_feedforward=2*c.semantic_dim,dropout=0.,batch_first=True,norm_first=True)
            for _ in range(c.object_decoder_blocks)])
        self.scene_position=nn.Linear(4,c.semantic_dim)
        self.query_position=nn.Linear(3,c.semantic_dim)
        self.image_position=nn.Linear(2,c.semantic_dim)
        self.query_type=nn.Embedding(2,c.semantic_dim)
        self.visible=nn.Linear(2*c.semantic_dim,1)
        self.detection=nn.Linear(c.semantic_dim,1)
        # Neutral learned gates; no GT forcing or permissive birth override.
        nn.init.zeros_(self.birth.bias)

    def empty_objects(self,device):
        c=self.cfg;n=c.max_objects
        q=self.stuff.new_zeros(1,n,c.semantic_dim).to(device)
        return ObjectState(q,torch.full((1,n),-1,device=device,dtype=torch.long),
            q.new_zeros(1,n,c.identity_dim),q.new_zeros(1,n),
            torch.zeros(1,n,device=device,dtype=torch.bool),q.new_zeros(1,n,3),q.new_ones(1,n,3)*.1)

    def candidate_objects(self,semantic,decoded,current,masks,pointmap,mask_scores=None):
        c=self.cfg;chosen=[];original=[]
        for i,mask in enumerate(masks):
            mask=mask.bool()
            if int(mask.sum())<c.min_mask_pixels:continue
            if any(float((mask&o).sum()/(mask|o).sum().clamp_min(1))>c.duplicate_mask_iou for o in chosen):continue
            chosen.append(mask);original.append(i)
            if len(chosen)==c.max_objects:break
        q,centers,indices=self.current_proposals(current,pointmap.detach(),chosen)
        n=q.shape[1];active=torch.ones(1,n,device=q.device,dtype=torch.bool)
        source=[original[i] for i in indices]
        prior=q.new_tensor([[float(mask_scores[i]) for i in source]]).clamp(0,1) if mask_scores is not None else q.new_ones(1,n)
        return ObjectState(q,torch.arange(n,device=q.device)[None],F.normalize(self.identity(q),dim=-1),
            prior,active,centers,centers.new_full(centers.shape,.1)),source

    def evidence(self,semantic,decoded,spatial):
        feature=self.semantic_fuse(torch.cat((self.recon(decoded.detach()),semantic.semantic_tokens),-1))
        position=torch.cat((spatial.anchor_centers.detach(),spatial.anchor_radii.detach()),-1)
        return feature+self.scene_position(position)

    def propagate(self,old,proposal,current,scene_evidence,camera,k):
        c=self.cfg;active=old.active_mask[0].nonzero().flatten();h=len(active)
        raw=torch.cat((old.object_queries[:,active],proposal.object_queries),1)
        centers=torch.cat((old.centers[:,active],proposal.centers),1)
        types=torch.cat((torch.zeros(h,device=raw.device,dtype=torch.long),
                         torch.ones(proposal.object_queries.shape[1],device=raw.device,dtype=torch.long)))
        query=raw+self.query_position(centers.detach())+self.query_type(types)[None]
        height,width=current.shape[-2:]
        y,x=torch.meshgrid(torch.linspace(-1,1,height,device=current.device),torch.linspace(-1,1,width,device=current.device),indexing='ij')
        image=current.flatten(2).transpose(1,2)+self.image_position(torch.stack((x,y),-1).reshape(1,-1,2))
        context=torch.cat((image,*scene_evidence),1)
        if query.shape[1]:
            for block in self.object_decoder:
                if c.checkpoint_blocks and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    query=checkpoint(block,query,context,use_reentrant=False)
                else:query=block(query,context)
        decoded=query
        # Predict visibility using observation-conditioned decoded queries.
        visibility=self.visible(torch.cat((raw[:,:h],decoded[:,:h]),-1)).squeeze(-1)
        if h:
            local=(old.centers[:,active].float()-camera[:,:3,3][:,None])@camera[:,:3,:3].float()
            uv=local[...,:2]/local[...,2:].clamp_min(1e-6)*k[:,None,:2]+k[:,None,2:]
            in_view=(local[...,2]>0)&(uv[...,0]>=0)&(uv[...,1]>=0)&(uv[...,0]<c.image_size)&(uv[...,1]<c.image_size)
        else:in_view=torch.empty(1,0,device=raw.device,dtype=torch.bool)
        gate=visibility.sigmoid()*in_view*c.object_update_max
        updated=old.object_queries.clone()
        updated[:,active]=(raw[:,:h]+gate[...,None]*(decoded[:,:h]-raw[:,:h])).to(updated.dtype)
        pq=decoded[:,h:]
        birth_logits=self.birth(pq).squeeze(-1);detection_logits=self.detection(pq).squeeze(-1)
        detection_probability=detection_logits.float().sigmoid()*proposal.object_confidence.float()
        score=birth_logits.float().sigmoid()*detection_probability
        eligible=(birth_logits.sigmoid()[0]>=c.birth_threshold)&(detection_probability[0]>=c.birth_threshold)
        selected=eligible.nonzero().flatten()
        selected=selected[score[0,selected].argsort(descending=True,stable=True)]
        free=(~old.active_mask[0]).nonzero().flatten();overflow=max(0,len(selected)-len(free))
        selected=selected[:len(free)];slots=free[:len(selected)]
        mask=old.active_mask.clone();ids=old.object_ids.clone();confidence=old.object_confidence.clone()
        loc=old.centers.clone();scale=old.scales.clone()
        if len(selected):
            updated[:,slots]=pq[:,selected].to(updated.dtype);mask[:,slots]=True;ids[:,slots]=slots
            confidence[:,slots]=score[:,selected].to(confidence.dtype)
            loc[:,slots]=proposal.centers[:,selected].to(loc.dtype)
            scale[:,slots]=proposal.scales[:,selected].to(scale.dtype)
        objects=ObjectState(updated,ids,F.normalize(self.identity(updated),dim=-1),confidence,mask,loc,scale)
        proposals=ObjectState(pq,proposal.object_ids,F.normalize(self.identity(pq),dim=-1),score,
                             proposal.active_mask,proposal.centers,proposal.scales)
        kinds=torch.full((c.max_objects,),3,device=raw.device,dtype=torch.long)
        kinds[active]=0;kinds[slots]=1
        return objects,proposals,dict(birth_logits=birth_logits,detection_logits=detection_logits,
            admitted_proposals=selected,admitted_slots=slots,object_kinds=kinds,
            history_slots=active,visibility_logits=visibility,visibility_gate=gate,
            history_update_norm=(updated[:,active]-old.object_queries[:,active]).float().norm(dim=-1),
            overflow=overflow,proposal_queries=pq)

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

