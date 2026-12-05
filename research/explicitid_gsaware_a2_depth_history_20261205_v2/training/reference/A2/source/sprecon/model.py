"""Reuse ESAM lift / PointNeighborhoodEncoder / geometry-aware pooling; centers only in B2."""
import math
import types
import time
import torch
from torch import nn
from sprecon.allocation import allocate


class LocalCenters(nn.Module):
    def __init__(self, width=2048, feature_dim=256, children=64, rank=16):
        super().__init__();self.child_count=children;self.rank=rank
        self.query=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,children*rank))
        self.key=nn.Linear(feature_dim+3,rank,bias=False)
        self.structure=nn.Linear(feature_dim,rank)
        self.last={};self.profile=False;self.timings=[]

    def forward(self,tokens,raw,anchor,radius,support,features,sp_query,mask,confidence):
        if self.profile:
            torch.cuda.synchronize();tick=time.perf_counter()
        # All geometry/scales are detached input observables; no learned escape gate.
        delta=support-anchor[:,:,None]
        distances=delta.norm(dim=-1).masked_fill(~mask,0)
        local_scale=distances.amax(-1).clamp_min(.1*radius).minimum(2*radius)
        count=mask.sum(-1)
        # Confidence is the support's empirical scene percentile in [0,1].
        conf=(confidence*mask).sum(-1)/count.clamp_min(1)
        reliability=(count.float()/8).clamp(max=1)*conf
        fallback=(count<3)|(distances.amax(-1)<1e-6)
        q=self.query(tokens).reshape(*tokens.shape[:2],self.child_count,self.rank)
        q=q+self.structure(sp_query)[:,:,None]
        k=self.key(torch.cat((features,delta/radius[:,:,None,None].clamp_min(1e-6)),-1))
        logits=torch.einsum('bnjr,bnkr->bnjk',q,k)/math.sqrt(self.rank)
        weights=logits.masked_fill(~mask[:,:,None],-torch.inf).softmax(-1)
        barycenter=torch.einsum('bnjk,bnkc->bnjc',weights,support)
        # Reliable support gets .25 local scale; unreliable gets up to 1 local scale.
        limit=local_scale*(1-.75*reliability)
        residual=limit[:,:,None,None]*raw.float().tanh()
        centers=barycenter+residual
        controlled=anchor[:,:,None]+2*radius[:,:,None,None]*raw.float().tanh()
        centers=torch.where(fallback[:,:,None,None],controlled,centers)
        self.last=dict(weights=weights.detach(),barycenter=barycenter.detach(),residual=residual.detach(),
            limit=limit.detach(),reliability=reliability.detach(),fallback=fallback.detach(),
            centers=centers.detach(),support=support.detach(),mask=mask.detach())
        if self.profile:
            torch.cuda.synchronize();self.timings.append(time.perf_counter()-tick)
        return centers


class SpatialInitializer(nn.Module):
    def __init__(self,config,width=2048,budget=1024):
        super().__init__()
        self.budget=int(budget)
        from tokengs.models.unified_superpoints import SuperpointQueryInitializer
        self.input=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,config.dim))
        self.pool=SuperpointQueryInitializer(config)
        self.projection=nn.Linear(config.dim,width) # nonzero standard init, gradients from step 1
        self.last={};self.profile=False;self.timings=[]

    def forward(self,cloud,seed):
        from tokengs.models.unified_superpoints import scatter_mean
        from tokengs.models.gfm_dual_stream_components import gfm_grid,sample_anchor_gfm
        if self.profile:
            torch.cuda.synchronize();tick=time.perf_counter()
        rgb=seed['rgb'];omega=seed['omega'];points=cloud['points']
        plan=allocate(points,cloud['point_superpoint_ids'],budget=self.budget)
        # Sample frozen four-layer VGGT descriptors on EXACT original source mapping.
        raw=sample_anchor_gfm(gfm_grid(omega['patch_layers']),cloud['source_indices'][None],image_hw=tuple(rgb.shape[-2:]))[0].detach()
        feat=scatter_mean(self.input(raw),cloud['source_to_point'],len(points))
        pooled=self.pool(dict(cloud,features=feat))
        ix=plan['indices'];owner=plan['owner'];mu=points[ix];ell=cloud['scale'].clamp_min(.05)
        d=torch.cdist(mu,mu);d.fill_diagonal_(torch.inf)
        radius=d.topk(6,largest=False).values[:,-1].clamp(min=.01*ell,max=.3*ell)
        # Representative source observation for every fused point, never nearest-center relabeling.
        first=torch.full((len(points),),len(raw),device=points.device,dtype=torch.long)
        first.scatter_reduce_(0,cloud['source_to_point'],torch.arange(len(raw),device=points.device),reduce='amin')
        pixels=cloud['source_indices'][first[ix]]
        color=rgb.permute(0,1,3,4,2).reshape(-1,3)[pixels]
        visual=sample_anchor_gfm(gfm_grid(omega['patch_layers']),pixels[None],image_hw=tuple(rgb.shape[-2:]))
        near=plan['support'];conf=omega['confidence'].reshape(-1)[cloud['source_indices']]
        # Stable empirical confidence percentile, computed from Context only.
        percentile=torch.argsort(torch.argsort(conf,stable=True),stable=True).float()/max(1,len(conf)-1)
        confidence=scatter_mean(percentile[:,None],cloud['source_to_point'],len(points)).squeeze(-1)
        result=dict(seed,mu=mu[None]*4,radius=radius[None]*4,color=color[None],visual=visual,indices=pixels[None],
            sp_query=pooled['query'][:,owner],sp_owner=owner[None],
            support=points[near][None]*4,support_features=pooled['point_features'][near][None],
            support_mask=plan['support_mask'][None],support_confidence=confidence[near][None],plan=plan)
        self.last=plan['diagnostics']
        if self.profile:
            torch.cuda.synchronize();self.timings.append(time.perf_counter()-tick)
        return result


def install(model,mode):
    """Call AFTER original seed42 construction/strict ZERO initialization, BEFORE optimizer/DDP."""
    if mode=='B0':return model
    if mode not in ('B1','B2','B3'):raise ValueError(mode)
    native=model.core.reconstruction
    # B1/B2 shared modules and RNG clocks are identical.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20261121)
        native.sp_initializer=SpatialInitializer(model.config,native.opt.enc_embed_dim,budget=getattr(native.opt,'num_gs_tokens',1024))
        if mode in ('B2','B3'):
            if mode=='B3':
                from sprecon.surface_components import SurfaceCenters
                center_type=SurfaceCenters
            else:center_type=LocalCenters
            native.sp_centers=center_type(native.opt.enc_embed_dim,model.config.dim)
    native.sp_initializer.to(next(native.parameters()).device)
    if mode in ('B2','B3'):native.sp_centers.to(next(native.parameters()).device)
    original_prepare=model.core.prepare_memory
    def prepare(self,omega,rgb,renderer):
        memory=original_prepare(omega,rgb,renderer)
        memory['anchor_seed']['rgb']=rgb.detach()
        return memory
    model.core.prepare_memory=types.MethodType(prepare,model.core)
    original_forward=model.core.forward
    def core_forward(self,cloud,memory,superpoint_ids=None):
        memory=dict(memory)
        memory['anchor_seed']=self.reconstruction.sp_initializer(cloud,memory['anchor_seed'])
        return original_forward(cloud,memory,superpoint_ids)
    model.core.forward=types.MethodType(core_forward,model.core)
    def add_structure(module,args,output):
        return output+native.sp_initializer.projection(native.anchor_seed['sp_query'])
    native.anchor_visual.register_forward_hook(add_structure)
    if mode in ('B2','B3'):
        def decode(self,tokens,mu,radius):
            raw=self.non_rgb_activation_head.deconv(tokens).reshape(*tokens.shape[:2],64,10)
            if mode=='B3':
                from sprecon.numeric_head import shape_from_raw
                h=self.non_rgb_activation_head
                shape=shape_from_raw(raw,h.scale_shift,h.scale_cap)
            else:shape=self.non_rgb_activation_head(tokens)[...,3:]
            s=self.anchor_seed
            args=(tokens.float(),raw[...,:3],mu,radius,s['support'],s['support_features'],
                  s['sp_query'],s['support_mask'],s['support_confidence'])
            self._sp_last_inputs=tuple(x.detach() for x in args)
            pos=self.sp_centers(*args)
            return torch.cat((pos.flatten(1,2),shape.float()),-1)
        native._decode_partial_gaussians_at=types.MethodType(decode,native)
    return model
