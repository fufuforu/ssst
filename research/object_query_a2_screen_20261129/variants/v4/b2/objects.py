"""Fixed learned object slots; recurrent queries and token-level assignments."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from streaming_v1.objects import PersistentUnderstanding
from streaming_v1.state import ObjectState


class Understanding(PersistentUnderstanding):
    def __init__(self,c):
        from types import SimpleNamespace
        super().__init__(SimpleNamespace(semantic_dim=c.semantic_dim,decoder_dim=c.decoder_dim,
            heads=c.heads,max_object_queries=c.max_objects,identity_dim=c.identity_dim,birth_threshold=c.birth_threshold))
        # Preserve the semantic-token update and classification interfaces only.
        del self.object_update,self.affinity,self.proposal,self.birth,self.recon
        del self.child_index,self.child_mlp,self.semantic_fuse
        self.cfg=c
        self.initial=nn.Parameter(torch.randn(1,c.max_objects,c.semantic_dim)*.02)
        self.anchor_projection=nn.Sequential(nn.LayerNorm(c.dim),nn.Linear(c.dim,c.semantic_dim))
        self.semantic_projection=nn.Linear(c.semantic_dim,c.semantic_dim)
        self.anchor_position=nn.Linear(4,c.semantic_dim)
        self.token_key=nn.Sequential(nn.LayerNorm(c.semantic_dim),nn.Linear(c.semantic_dim,c.semantic_dim))
        self.object_decoder=nn.ModuleList([nn.TransformerDecoderLayer(c.semantic_dim,c.heads,
            dim_feedforward=2*c.semantic_dim,dropout=0.,batch_first=True,norm_first=True)
            for _ in range(c.object_decoder_blocks)])
        self.visible=nn.Linear(2*c.semantic_dim,1)

    def empty_objects(self,device):
        c=self.cfg;q=self.initial.to(device);n=c.max_objects
        return ObjectState(q,torch.arange(n,device=device)[None],F.normalize(self.identity(q),dim=-1),
            q.new_zeros(1,n),torch.ones(1,n,device=device,dtype=torch.bool),q.new_zeros(1,n,3),q.new_ones(1,n,3)*.1)

    def token_features(self,semantic,spatial):
        # Keep the existing understanding/geometry task-isolation boundary.
        anchor=spatial.latent_tokens.detach() if self.cfg.detach_anchor_for_understanding else spatial.latent_tokens
        position=torch.cat((spatial.anchor_centers.detach(),spatial.anchor_radii.detach()),-1)
        return self.anchor_projection(anchor)+self.semantic_projection(semantic.semantic_tokens)+self.anchor_position(position)

    def propagate(self,old,candidate,csemantic,historical,hsemantic,camera,k):
        c=self.cfg;context=[self.token_features(csemantic,candidate)]
        if historical is not None:context.append(self.token_features(hsemantic,historical))
        context=torch.cat(context,1);query=old.object_queries
        for block in self.object_decoder:
            if c.checkpoint_blocks and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                query=checkpoint(block,query,context,use_reentrant=False)
            else:query=block(query,context)
        logits=self.visible(torch.cat((old.object_queries,query),-1)).squeeze(-1)
        occupied_before=old.object_confidence.detach()>=c.birth_threshold
        local=(old.centers.float()-camera[:,:3,3][:,None])@camera[:,:3,:3].float()
        pixel=local[...,:2]/local[...,2:].clamp_min(1e-6)*k[:,None,:2]+k[:,None,2:]
        in_view=(local[...,2]>0)&(pixel[...,0]>=0)&(pixel[...,1]>=0)&(pixel[...,0]<c.image_size)&(pixel[...,1]<c.image_size)
        gated=logits.float().sigmoid()*in_view*c.object_update_max
        # Unoccupied slots are never prevented from discovering a new object.
        gate=torch.where(occupied_before,gated,torch.ones_like(gated))
        updated=old.object_queries+gate[...,None]*(query-old.object_queries)
        classes=self.class_head(self.class_ln(updated))
        confidence=classes.float().softmax(-1)[...,:18].amax(-1)
        confidence=torch.maximum(old.object_confidence.float(),confidence)
        occupied=confidence.detach()>=c.birth_threshold
        objects=ObjectState(updated,old.object_ids,F.normalize(self.identity(updated),dim=-1),confidence,
            old.active_mask,old.centers,old.scales)
        kinds=torch.full((c.max_objects,),3,device=updated.device,dtype=torch.long)
        kinds[occupied_before[0]]=0;kinds[(occupied&~occupied_before)[0]]=1
        return objects,dict(visibility_logits=logits,visibility_gate=gate,
            history_update_norm=(updated-old.object_queries).float().norm(dim=-1),
            occupied_before=occupied_before,occupied=occupied,object_kinds=kinds)

    def associate(self,objects,semantic,gs,decoded,spatial):
        feature=self.token_key(self.token_features(semantic,spatial))
        queries=torch.cat((objects.object_queries,self.stuff.expand(1,-1,-1)),1)
        logits=feature@self.mask_head(queries).transpose(1,2)/math.sqrt(self.cfg.semantic_dim)
        probability=logits.float().softmax(-1)
        classes=self.class_head(self.class_ln(objects.object_queries))
        return dict(gaussians=gs,token_membership=probability,token_membership_logits=logits,
            membership=probability.repeat_interleave(self.cfg.children,dim=1),
            class_logits=classes,p_class=classes.float().softmax(-1),object_ids=objects.object_ids,
            active_mask=objects.active_mask,identity_embeddings=F.normalize(self.identity(objects.object_queries),dim=-1))

    @torch.no_grad()
    def update_geometry(self,objects,association,spatial,contribution,propagation):
        c=self.cfg;n=spatial.latent_tokens.shape[1]
        weight=(association['membership'][...,:c.max_objects].detach()*contribution.reshape(1,-1,1)).reshape(1,n,c.children,c.max_objects).sum(2)
        mass=weight.sum(1);weight=weight/mass[:,None].clamp_min(1e-8)
        centers=weight.transpose(1,2)@spatial.anchor_centers.detach()
        variance=torch.einsum('bnq,bnqd->bqd',weight,(spatial.anchor_centers.detach()[:,:,None]-centers[:,None]).square())
        observed=mass>c.object_visibility_mass
        gate=propagation['visibility_gate'].detach()[...,None]
        centers=objects.centers+gate*(centers-objects.centers)
        scales=objects.scales+gate*((variance+.000025).sqrt()-objects.scales)
        return ObjectState(objects.object_queries,objects.object_ids,objects.identity_embeddings,objects.object_confidence,
            objects.active_mask,torch.where(observed[...,None],centers,objects.centers),
            torch.where(observed[...,None],scales,objects.scales))
