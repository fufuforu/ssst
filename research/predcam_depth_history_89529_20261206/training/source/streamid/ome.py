"""Gaussian-aware, Thing-ID-routed bidirectional updates; ALL tokens retained.

All attention reads the same pre-update pair. Routing/selection is discrete and
never propagates RGB gradients into object/identity heads. No state is stored in
this module: callers own the records, avoiding train/eval or scene leakage.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .gaussian_geometry import GaussianGroupEncoder,gs_metadata,scene_frame,refresh_metadata
from .vendor.s2tok.rope3d import Rope3D


class ObjectMemoryExpansion(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261204)
            d=c.reconstruction_dim;h=c.ome_dim
            self.norm=nn.LayerNorm(d)
            self.query=nn.Linear(d,h);self.key=nn.Linear(d,h);self.value=nn.Linear(d,h)
            self.color_norm=nn.LayerNorm(d);self.color_value=nn.Linear(d,h)
            self.position=nn.Sequential(nn.Linear(3,h),nn.GELU(),nn.Linear(h,h))
            self.token_out=nn.Linear(h,d);self.color_out=nn.Linear(h,d)
            # Small bounded residuals, with nonzero attention gradients at step1.
            self.token_gate=nn.Parameter(torch.tensor(.1));self.color_gate=nn.Parameter(torch.tensor(.1))
        if c.ome_mode!='update':raise ValueError('GS-aware experiment supports update only; no error head/selection')
        # Preserve the control RNG clock/common head initialization, then
        # remove the additive position module entirely from the actual model.
        del self.position
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261206)
            self.group_encoder=GaussianGroupEncoder(c.ome_group_dim)
            self.group_query=nn.Linear(c.ome_group_dim,h)
            self.group_key=nn.Linear(c.ome_group_dim,h)
        if h<6*c.ome_rope_pairs_per_axis:raise ValueError('3D RoPE does not fit attention dimension')
        self.rope=Rope3D(c.ome_rope_pairs_per_axis)

    def routes(self,channels):
        # A2 independent sigmoid layout has slots+2 Stuff channels, NO void.
        # Choose the dominant accepted channel; Stuff and all-zero tokens do
        # not enter Thing-ID attention. Never renormalize across query/ID slots.
        if channels.shape[-1]!=self.c.id_slots+2:raise ValueError('A2 OME expects independent ID+2Stuff channels')
        mass,index=channels.detach().max(-1)
        return index.masked_fill((mass<=0)|(index>=self.c.id_slots),-1)

    def _pair(self,current,history,current_color,history_color,cpos,hpos,cweight,hweight,cattrs,hattrs,origin,radius):
        cn=self.norm(current);hn=self.norm(history)
        cg=self.group_encoder(cattrs,cpos,radius);hg=self.group_encoder(hattrs,hpos,radius)
        cq=self.query(cn)+self.group_query(cg);hq=self.query(hn)+self.group_query(hg)
        ck=self.key(cn)+self.group_key(cg);hk=self.key(hn)+self.group_key(hg)
        # Both frames/directions use the SAME causal scene frame and wavelength
        # anchors; no per-query/per-frame normalization or raw-anchor positions.
        top=(2./self.c.ome_rope_rho_ref)*radius;bottom=24.*radius
        def rotate(value,pos):
            count=len(pos)
            return self.rope(value[None,None],(pos-origin)[None],top.expand(1,count),bottom.expand(1,count))[0,0]
        cq=rotate(cq,cpos);ck=rotate(ck,cpos);hq=rotate(hq,hpos);hk=rotate(hk,hpos)
        cv=self.value(cn);hv=self.value(hn)
        ccv=self.color_value(self.color_norm(current_color));hcv=self.color_value(self.color_norm(history_color))
        cm=F.scaled_dot_product_attention(cq[None,None],hk[None,None],torch.cat((hv,hcv),-1)[None,None],attn_mask=hweight.clamp_min(1e-6).log()[None,None,None])[0,0]
        hm=F.scaled_dot_product_attention(hq[None,None],ck[None,None],torch.cat((cv,ccv),-1)[None,None],attn_mask=cweight.clamp_min(1e-6).log()[None,None,None])[0,0]
        cm,ccm=cm.chunk(2,-1);hm,hcm=hm.chunk(2,-1)
        return cm,hm,ccm,hcm

    def append(self,records,current,reconstruction):
        """Simultaneous pre-update attention; re-decode then refresh detached GS state."""
        zero=current['tokens'].sum()*0
        stats=dict(matched_tokens=0,updated_history_tokens=0,input_tokens=len(current['tokens']),retained_tokens=len(current['tokens']))
        if not records:return records+[current],zero,stats
        lengths=[len(r['tokens']) for r in records]
        old={k:torch.cat([r[k] for r in records],0) for k in current}
        cr=self.routes(current['channels']);hr=self.routes(old['channels'])
        ct=current['tokens'];cc=current['color_tokens'];ht=old['tokens'];hc=old['color_tokens']
        current_updated=torch.zeros(len(ct),dtype=torch.bool,device=ct.device)
        history_updated=torch.zeros(len(ht),dtype=torch.bool,device=ht.device)
        origin,radius=scene_frame(torch.cat((current['gs_center'],old['gs_center'])),torch.cat((current['gs_mass'],old['gs_mass'])),self.c.ome_radius_floor)
        for word in torch.unique(cr[cr>=0]).tolist():
            ci=(cr==word).nonzero().flatten();hi=(hr==word).nonzero().flatten()
            if not len(hi):continue  # new IDs always expand directly
            cw=current['channels'][ci,word].detach().float();hw=old['channels'][hi,word].detach().float()
            args=(current['tokens'][ci],old['tokens'][hi],current['color_tokens'][ci],old['color_tokens'][hi],current['gs_center'][ci],old['gs_center'][hi],cw,hw,current['gs_attributes'][ci],old['gs_attributes'][hi],origin,radius)
            if self.c.checkpoint_blocks and self.training and torch.is_grad_enabled():cm,hm,ccm,hcm=checkpoint(self._pair,*args,use_reentrant=False)
            else:cm,hm,ccm,hcm=self._pair(*args)
            tg=.1*self.token_gate.tanh();cg=.1*self.color_gate.tanh()
            ct=ct.index_copy(0,ci,(current['tokens'][ci]+tg*cw[:,None]*self.token_out(cm)).to(ct.dtype))
            ht=ht.index_copy(0,hi,(old['tokens'][hi]+tg*hw[:,None]*self.token_out(hm)).to(ht.dtype))
            cc=cc.index_copy(0,ci,(current['color_tokens'][ci]+cg*cw[:,None]*self.color_out(ccm)).to(cc.dtype))
            hc=hc.index_copy(0,hi,(old['color_tokens'][hi]+cg*hw[:,None]*self.color_out(hcm)).to(hc.dtype))
            stats['matched_tokens']+=len(ci);stats['updated_history_tokens']+=len(hi)
            current_updated[ci]=True;history_updated[hi]=True
        old=dict(old,tokens=ht,color_tokens=hc)
        updated=[];start=0
        for length in lengths:
            updated.append({k:v[start:start+length] for k,v in old.items()});start+=length
        current=dict(current,tokens=ct,color_tokens=cc)
        updated.append(current)
        masks=list(history_updated.split(lengths))+[current_updated]
        updated=refresh_metadata(reconstruction,updated,masks,self.c.children,self.c.ome_median_iterations)
        return updated,zero,stats


def record_from_frame(result,t,channels,children,median_iterations=8):
    n=result['tokens'].shape[2]
    if channels.shape[0]!=n*children:raise ValueError('Gaussian channels and parent token order disagree')
    parent=channels.reshape(n,children,-1)
    if not torch.allclose(parent,parent[:,:1].expand_as(parent),atol=1e-6):raise ValueError('OME requires inherited parent membership')
    return dict(tokens=result['tokens'][0,t],color_tokens=result['color_tokens'][0,t],
        anchors=result['anchors'][0,t],radii=result['anchor_radii'][0,t],channels=parent[:,0],
        **gs_metadata(result['gaussians'][0,t],children,median_iterations))


def decode_records(reconstruction,records,children):
    tokens=torch.cat([r['tokens'] for r in records],0)[None]
    colors=torch.cat([r['color_tokens'] for r in records],0)[None]
    anchors=torch.cat([r['anchors'] for r in records],0)[None]
    radii=torch.cat([r['radii'] for r in records],0)[None]
    channels=torch.cat([r['channels'] for r in records],0).repeat_interleave(children,0)[None]
    gs=reconstruction.decode_tokens(tokens,colors,anchors,radii)
    return dict(gaussians=gs,channels=channels,num_tokens=tokens.shape[1])
