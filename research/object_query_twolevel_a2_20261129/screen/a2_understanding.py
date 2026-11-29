"""Stateless A2 superpoint initialization and contribution-gated GS features.

Equations: qp_anchor_joint4.py; DynamicPanopticController.gaussian_child_features;
ObjectLocusV3SetController.encode_token. No temporal semantic state exists here.
"""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from streaming_v1.state import ObjectState
from b2.source_location import install
install()
A2=Path('/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/A2')
if str(A2/'model_code') not in sys.path:sys.path.insert(0,str(A2/'model_code'))
from tokengs.models.unified_superpoints import SuperpointQueryInitializer,UnifiedQueryConfig


class Base(nn.Module):
    def __init__(self,c,local_features=True):
        super().__init__();self.cfg=c;self.c=c;s=c.semantic_dim
        self.identity=nn.Linear(s,c.identity_dim);self.affinity=nn.Sequential(nn.Linear(4,32),nn.GELU(),nn.Linear(32,1))
        self.birth=nn.Linear(s,1);self.class_ln=nn.LayerNorm(s);self.class_head=nn.Linear(s,19)
        self.mask_head=nn.Sequential(nn.Linear(s,s),nn.GELU(),nn.Linear(s,s));self.stuff=nn.Parameter(torch.randn(1,2,s)*.02)
        if local_features:
            self.query_initializer=SuperpointQueryInitializer(UnifiedQueryConfig(dim=s,heads=c.heads,max_superpoints=512))
            self.recon=nn.Sequential(nn.LayerNorm(c.dim),nn.Linear(c.dim,1024))
            self.ln_h=nn.LayerNorm(1024,eps=1e-5);self.proj_h=nn.Linear(1024,s);self.proj_m=nn.Linear(4,s);self.ln_x=nn.LayerNorm(s,eps=1e-5)
            self.W_mask_a=nn.Linear(s,s);self.ln_mask_a=nn.LayerNorm(s,eps=1e-5)
            self.child_index=nn.Embedding(64,16);self.child_mlp=nn.Sequential(nn.Linear(s+30,s),nn.GELU(),nn.Linear(s,s));self.W_res=nn.Linear(s,s)
            # A2 controller initialization: Xavier feature layers, zero local residual outputs.
            for module in [self.proj_h,self.proj_m,self.W_mask_a,*self.child_mlp,self.W_res]:
                if isinstance(module,nn.Linear):
                    nn.init.xavier_uniform_(module.weight);nn.init.zeros_(module.bias)
            for module in [self.child_mlp[-1],self.W_res]:
                nn.init.zeros_(module.weight);nn.init.zeros_(module.bias)
            nn.init.normal_(self.child_index.weight,std=.02)
    def current_proposals(self,frame):
        cloud=frame['proposal_cloud']
        if self.cfg.checkpoint_blocks and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            under=checkpoint(self.query_initializer,cloud,use_reentrant=False)
        else:under=self.query_initializer(cloud)
        counts=under['superpoint_counts'];selected=counts.argsort(descending=True,stable=True)[:self.cfg.max_objects]
        q=under['query'][:,selected];centers=under['centers'][:,selected]
        height,width=frame['pointmap'].shape[1:3]
        # Exact A2 source support; SAM expansion uses predicted supports only.
        source=cloud['source_indices']%(height*width);labels=under['source_superpoint_ids']
        owner=labels.new_full((len(counts),),-1);owner[selected]=torch.arange(len(selected),device=q.device)
        assignment=owner[labels];valid=assignment>=0
        support=torch.zeros(len(selected),height*width,device=q.device,dtype=torch.bool)
        support[assignment[valid],source[valid]]=True
        sam=list(frame['masks'])
        if sam:
            sam=torch.stack(sam).bool().flatten(1)
            overlap=q.new_zeros(len(sam),len(selected)).scatter_add_(1,assignment[valid][None].expand(len(sam),-1),sam[:,source[valid]].to(q.dtype))
            amount,best=overlap.max(0);expand=amount>support.sum(-1)*.5
            support=torch.where(expand[:,None],sam[best],support)
        masks=list(support.reshape(-1,height,width).unbind())
        active=torch.ones(1,len(selected),device=q.device,dtype=torch.bool)
        return ObjectState(q,torch.arange(len(selected),device=q.device)[None],F.normalize(self.identity(q),dim=-1),
            q.new_ones(1,len(selected)),active,centers,under['radii'][:,selected,None].expand(-1,-1,3)),masks
    def gs_features(self,gs,decoded,spatial,evidence,mass):
        # Geometry is detached exactly as in A2; task gradients stay isolated.
        grouped=gs.detach().reshape(1,-1,16,23)
        mu=grouped[...,:3].mean(2);radii=grouped[...,4:7].mean((2,3)).clamp_min(2.5e-5)
        origin=mu.mean(1,keepdim=True);ell=(mu-origin).square().sum(-1).mean(-1).sqrt().clamp_min(.05).detach()
        h=self.recon(decoded.detach());geom=torch.cat((mu/ell[:,None,None],(radii/ell[:,None]).clamp(1e-4,1e4).log()[...,None]),-1)
        a=self.ln_x(self.proj_h(self.ln_h(h))+self.proj_m(geom));f=self.ln_mask_a(self.W_mask_a(a))
        child=gs.detach().reshape(1,-1,16,23);radius=radii[:,:,None,None]
        descriptor=torch.cat((((child[...,:3]-mu[:,:,None])/(radius+1e-6)).clamp(-5,5),
            (child[...,4:7].clamp_min(1e-8)/(radius+1e-6)).log().clamp(-5,5),child[...,7:11],child[...,3:4],child[...,11:14]*.28209479177387814+.5),-1)
        def chunk(anchor,mask_anchor,desc,ev,weight):
            emb=self.child_index.weight[:16][None,None].expand(1,anchor.shape[1],-1,-1)
            local=mask_anchor[:,:,None]+self.child_mlp(torch.cat((anchor[:,:,None].expand(-1,-1,16,-1),desc,emb),-1))
            local=local.flatten(1,2);gate=weight/(weight+1.)
            return gate*ev+(1-gate)*local+.1*self.W_res(local).tanh()
        pieces=[];size=self.cfg.association_chunk_tokens
        for start in range(0,a.shape[1],size):
            stop=start+size;args=(a[:,start:stop],f[:,start:stop],descriptor[:,start:stop],evidence[:,start*16:stop*16],mass[:,start*16:stop*16])
            if self.cfg.checkpoint_blocks and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                pieces.append(checkpoint(chunk,*args,use_reentrant=False))
            else:pieces.append(chunk(*args))
        return torch.cat(pieces,1)
    def associate(self,objects,evidence,mass,gs,decoded,spatial):
        feature=self.gs_features(gs,decoded,spatial,evidence,mass)
        return self.associate_features(objects,gs,feature)
    def associate_features(self,objects,gs,feature):
        q=objects.object_queries;all_queries=torch.cat((q,self.stuff.expand(1,-1,-1)),1)
        logits=feature@self.mask_head(all_queries).transpose(1,2)
        enabled=torch.cat((objects.active_mask,objects.active_mask.new_ones(1,2)),1)
        classes=self.class_head(self.class_ln(q))
        return dict(gaussians=gs,membership=logits.sigmoid()*enabled[:,None],membership_logits=logits,class_logits=classes,
            p_class=classes.softmax(-1),object_ids=objects.object_ids,active_mask=objects.active_mask,identity_embeddings=F.normalize(self.identity(q),dim=-1))
