"""Causal scene-memory association. No geometry/token history is stored here."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .explicit_identity import ExplicitIdentity
from .gaussian_geometry import scene_frame


class RIAIdentity(ExplicitIdentity):
    def __init__(self,c,original,variant):
        super().__init__(c,original.projection.state_dict())
        self.load_state_dict(original.state_dict(),strict=True)
        self.variant=variant
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261207)
            d=c.id_feature_dim
            self.spatial_key=nn.Sequential(nn.LayerNorm(c.reconstruction_dim),nn.Linear(c.reconstruction_dim,d))
            self.spatial_value=nn.Sequential(nn.LayerNorm(c.reconstruction_dim),nn.Linear(c.reconstruction_dim,d))
            self.spatial_out=nn.Linear(d,d,bias=False)
            nn.init.zeros_(self.spatial_out.weight)
            self.geometry_score=nn.Sequential(nn.Linear(7,32),nn.GELU(),nn.Linear(32,1))
            self.geometry_gate=nn.Sequential(nn.Linear(8,32),nn.GELU(),nn.Linear(32,1))
            for layer in [self.geometry_score[-1],self.geometry_gate[-1]]:
                nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        for module in [self.spatial_key,self.spatial_value,self.spatial_out]:module.requires_grad_(variant in ['B1','B2','B3'])
        self.geometry_score.requires_grad_(variant in ['B2','B3'])
        self.geometry_gate.requires_grad_(variant=='B3')
        if variant=='B0c':
            del self.spatial_key,self.spatial_value,self.spatial_out,self.geometry_score,self.geometry_gate
        elif variant=='B1':del self.geometry_score,self.geometry_gate
        elif variant=='B2':del self.geometry_gate

    def pool(self,semantic,record,membership):
        """Independent membership, no cross-ID normalization; no support -> zero."""
        m=membership.detach().float().clamp_min(0)
        support=m.sum(0)>1e-6
        k=self.spatial_key(record['tokens'].detach().float())
        v=self.spatial_value(record['tokens'].detach().float())
        score=semantic@k.T/math.sqrt(k.shape[-1])+m.T.clamp_min(1e-8).log()
        score=score.masked_fill(m.T<=0,-1e4)
        return self.spatial_out(score.softmax(-1)@v)*support[:,None]

    @torch.no_grad()
    def geometry(self,current,history,cm,hm,ome):
        """Local child-GS matching; partial overlap supplies positive evidence only.

        At most16 membership/opacity-ranked parents per object, all16 children
        retained; per current parent compare children to two nearest historical
        parents. Shared scene gauge and frozen OME GroupEncoder/RoPE are reused.
        A lack of overlap produces unavailable evidence, never contradiction.
        """
        origin,radius=scene_frame(torch.cat((current['gs_center'],history['gs_center'])),torch.cat((current['gs_mass'],history['gs_mass'])),self.c.ome_radius_floor)
        def descriptors(r):
            group=ome.group_encoder(r['gs_attributes'],r['gs_center'],radius).float()
            x=ome.query(ome.norm(r['tokens'].detach().float()))+ome.group_query(group)
            top=(2/self.c.ome_rope_rho_ref)*radius;bottom=24*radius;n=len(x)
            x=ome.rope(x[None,None],(r['gs_center']-origin)[None],top.expand(1,n),bottom.expand(1,n))[0,0]
            return F.normalize(x,dim=-1)
        cg,hg=descriptors(current),descriptors(history)
        out=cm.new_zeros(cm.shape[1],hm.shape[1],7,dtype=torch.float32)
        def support(r,m,j):
            weights=m[:,j].float()*r['gs_mass'].clamp_min(0)
            ix=((m[:,j]>=.05)&(r['gs_mass']>.01)).nonzero().flatten()
            ix=ix[weights[ix].topk(min(16,len(ix))).indices]
            w=weights[ix];return ix,w/w.sum().clamp_min(1e-8)
        cs=[support(current,cm,j) for j in range(cm.shape[1])]
        hs=[support(history,hm,j) for j in range(hm.shape[1])]
        for qi,(ci,cw) in enumerate(cs):
            if len(ci)<3:continue
            for hj,(hi,hw) in enumerate(hs):
                if len(hi)<3:continue
                cp=current['gs_center'][ci];hp=history['gs_center'][hi]
                distance=torch.cdist(cp.float(),hp.float())/radius
                # Radius-aware bandwidth tolerates prediction errors; no object alignment.
                ca=current['gs_attributes'][ci];ha=history['gs_attributes'][hi]
                spread=(ca[...,4:7].mean()+ha[...,4:7].mean())/radius
                bandwidth=(.05+2*spread).clamp(.05,.25)
                kernel=torch.exp(-.5*(distance/bandwidth).square())
                cover_c=(kernel.max(1).values*cw).sum();cover_h=(kernel.max(0).values*hw).sum()
                # Partial visibility: high coverage in either direction suffices.
                available=(torch.maximum(cover_c,cover_h)>.15).float()
                nnix=distance.topk(min(2,len(hi)),largest=False,dim=1).indices
                hchild=ha[nnix,...,:3].reshape(len(ci),-1,3)
                childdist=torch.cdist(ca[...,:3].float(),hchild.float())/radius
                childweight=ca[...,3];childweight=childweight/childweight.sum(-1,keepdim=True).clamp_min(1e-8)
                child_match=(torch.exp(-.5*(childdist.min(-1).values/bandwidth).square())*childweight).sum(-1)
                child_score=(child_match*cw).sum()
                feat=(cg[ci]@hg[hi].T+1)/2
                local_feat=(feat*kernel).sum(1)/kernel.sum(1).clamp_min(1e-8)
                feature_score=(local_feat*cw).sum()
                joint=(kernel*feat).max(1).values@cw
                # Contradiction requires observed nearby support, NOT empty overlap.
                contradiction=available*torch.maximum(cover_c,cover_h)*(1-child_score)*(1-feature_score)
                out[qi,hj]=torch.stack((available,cover_c,cover_h,child_score,feature_score,joint,contradiction))
        return out

    def associate_scene(self,unknown,history_features,history_ids,current,records,cm,ome,geometry_evidence=None):
        with torch.autocast(unknown.device.type,enabled=False):
            return self._associate_scene(unknown.float(),history_features.float(),history_ids,current,records,cm,ome,geometry_evidence)

    def _associate_scene(self,unknown,history_features,history_ids,current,records,cm,ome,geometry_evidence=None):
        raw=super().associate(unknown,history_features,history_ids)
        if not len(history_ids) or not len(unknown) or self.variant=='B0c':return raw
        words=raw['words'];q=self.projection(unknown);h=self.projection(history_features)
        h=torch.stack([h[history_ids==w].mean(0) for w in words])
        old={k:torch.cat([r[k] for r in records],0) for k in records[0]}
        hm=old['channels'][:,words]
        qf=q+self.pool(q,current,cm);hf=h+self.pool(h,old,hm)
        cos=F.normalize(qf,dim=-1)@F.normalize(hf,dim=-1).T
        geo=cos.new_zeros(*cos.shape,7)
        if self.variant in ['B2','B3']:
            geo=self.geometry(current,old,cm,hm,ome) if geometry_evidence is None else geometry_evidence
            assert geo.shape==(*cos.shape,7)
            cos=cos+.25*torch.tanh(self.geometry_score(geo).squeeze(-1))*geo[...,0]
        oldlog=(cos*self.log_scale.exp().clamp(1,100)).log_softmax(-1)
        pnew=raw['p_new']
        if self.variant=='B3':
            best=oldlog.argmax(-1);g=geo[torch.arange(len(unknown),device=cos.device),best]
            stats=torch.cat((g,geo[...,0].mean(-1,keepdim=True)),-1)
            delta=self.geometry_gate(stats).squeeze(-1)*geo[...,0].amax(-1)
            gate_logit=raw['log_probs'][:,-1]-torch.logsumexp(raw['log_probs'][:,words],-1)
            pnew=(gate_logit+delta).sigmoid()
        lp=raw['log_probs'].clone()
        if self.variant!='B3':
            # Exact original NEW column and original semantic gate probability.
            logold=torch.logsumexp(raw['log_probs'][:,words],-1)
            lp[:,words]=logold[:,None]+oldlog
        else:
            lp[:,words]=torch.log1p(-pnew.clamp(max=1-1e-7))[:,None]+oldlog
            lp[:,-1]=pnew.clamp_min(1e-8).log()
        return dict(log_probs=lp,words=words,p_new=pnew,old_prob=oldlog.exp(),cos=cos,
                    semantic_cos=raw['cos'],geometry=geo,semantic_p_new=raw['p_new'])

    def runtime_scene(self,unknown,memory,current,records,cm,ome):
        if memory.features:
            h,_,ids,valid=memory.tensors();h=h[valid];ids=ids[valid]
        else:h=unknown.new_empty(0,unknown.shape[-1]);ids=torch.empty(0,device=unknown.device,dtype=torch.long)
        return self.associate_scene(unknown,h,ids,current,records,cm,ome)
