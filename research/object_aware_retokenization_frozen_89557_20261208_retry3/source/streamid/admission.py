"""Inference-only residual admission. No parameters, GT, fixed ratio or Top-K.

All candidates first take part in the unchanged bidirectional GS-aware update.
Project all child Gaussians together and quadrature-sample a single history
render. A CPU footprint ledger discounts same-route/same-depth duplicates;
there is no per-token render. Budget replay is confined to comparison arms.
"""
from dataclasses import dataclass
import math,time
import numpy as np
import torch
from torch.nn import functional as F
from .ome import decode_records
from .additional_supervision import context_depth_targets
from .gaussian_geometry import quaternion_matrix
from .vendor.local_renderer.sh1 import sh1_rgb


@dataclass(frozen=True)
class AdmissionConfig:
    mode:str='error_after'
    threshold:float=1.
    rgb_scale:float=.08
    depth_log_scale:float=.1
    uncovered_scale:float=.5
    route_confidence:float=.05
    route_margin:float=.01
    support_floor:float=1e-4
    tile:int=8
    depth_bin:float=.1
    diagnostic_before_after:bool=False
    seed:int=42


def sample(image,points):
    """image[1,C,H,W], pixel-center coordinates[G,Q,2] -> [G,Q,C]."""
    h,w=image.shape[-2:];grid=points*points.new_tensor([2/w,2/h])-1
    return F.grid_sample(image,grid[None],align_corners=False,padding_mode='zeros')[0].permute(1,2,0)


def confidence_cutoff(confidence):
    values=confidence[torch.isfinite(confidence)]
    return torch.quantile(values,.7) if values.numel() else confidence.new_tensor(float('inf'))


@torch.no_grad()
def footprints(gs,c2w,K,rgb,depth,confidence,children):
    from gsplat.cuda._torch_impl import _persp_proj
    g=gs.float();w2c=torch.linalg.inv(c2w.float());rot=w2c[:3,:3]
    xyz=g[:,:3]@rot.T+w2c[:3,3];z=xyz[:,2]
    qrot=quaternion_matrix(g[:,7:11]);cov=(qrot*g[:,None,4:7].square())@qrot.transpose(-1,-2)
    cov=rot[None]@cov@rot.T[None]
    safe=xyz.clone();safe[:,2]=safe[:,2].clamp_min(.01)
    means,cov2=_persp_proj(safe[None],cov[None],K[None],rgb.shape[-1],rgb.shape[-2]);means=means[0]
    cov2=cov2[0]+torch.eye(2,device=g.device)[None]*.3
    chol,info=torch.linalg.cholesky_ex(cov2)
    offsets=g.new_tensor([[0,0],[1.5,0],[-1.5,0],[0,1.5],[0,-1.5],[1,1],[1,-1],[-1,1],[-1,-1]])
    points=means[:,None]+torch.einsum('gij,qj->gqi',chol,offsets)
    h,w=rgb.shape[-2:]
    inside=(points[...,0]>=.5)&(points[...,0]<=w-.5)&(points[...,1]>=.5)&(points[...,1]<=h-.5)&(z[:,None]>.01)&(info[:,None]==0)
    observed=sample(rgb,points);pd=sample(depth,points)[...,0];cf=sample(confidence,points)[...,0]
    valid_d=torch.isfinite(pd)&(pd>.01)&torch.isfinite(cf)
    # High teacher confidence is used only as a predicted-depth reliability cue.
    cutoff=confidence_cutoff(confidence)
    confident=valid_d&(cf>=cutoff-1e-6*(1+cutoff.abs()))
    depth_ok=(torch.log(z[:,None].clamp_min(.01)/pd.clamp_min(.01)).abs()<.25)|(~confident)
    visibility=inside&depth_ok
    direction=F.normalize(g[:,:3]-c2w[:3,3],dim=-1)
    color=sh1_rgb(g[:,11:].reshape(-1,4,3),direction).clamp(0,1)
    fit=torch.exp(-(observed-color[:,None]).abs().mean(-1)/.25)
    quadrature=torch.exp(-offsets.square().sum(-1)/2)
    area=torch.linalg.det(cov2).clamp_min(0).sqrt().clamp(max=1024)
    weight=g[:,3,None]*quadrature[None]*area[:,None]/len(offsets)*visibility
    n=len(g)//children
    return dict(points=points,weight=weight.reshape(n,-1),fit=fit.reshape(n,-1),z=z[:,None].expand_as(weight).reshape(n,-1),visible=visibility.reshape(n,-1),opacity=g[:,3].reshape(n,children).sum(-1))


def score_footprints(f,need):
    values=sample(need,f['points'])[...,0].reshape_as(f['weight'])
    denom=f['weight'].sum(-1).clamp_min(1e-12)
    return (values*f['weight']*f['fit']).sum(-1)/denom


def historical_routes(channels,conf,margin):
    if not len(channels):return channels.new_empty(0,dtype=torch.long)
    mass,index=channels.detach().topk(2,-1)
    return index[:,0].masked_fill((mass[:,0]<conf)|((mass[:,0]-mass[:,1])<margin),-1)


def route_info(channels,old_channels,slots,conf,margin):
    values,indices=channels.detach().topk(2,-1)
    route=indices[:,0];mass=values[:,0]
    uncertain=(mass<conf)|((mass-values[:,1])<margin)
    oldroute=historical_routes(old_channels,conf,margin)
    # ID0 is valid. Stuff gets its own two persistent labels; zero/ambiguous
    # membership is protected, not silently treated as an existing Thing.
    new=~torch.isin(route,oldroute)
    protected=new|uncertain
    return route,protected,dict(new_route=int(new.sum()),uncertain_route=int(uncertain.sum()),new_Thing=int((new&(route<slots)).sum()),new_Stuff=int((new&(route>=slots)).sum()))


def geometry_scores(current,history,route,oldroute):
    centers=current['gs_center'].float();attrs=current['gs_attributes'].float()
    radius=((attrs[...,:3]-centers[:,None]).square().sum(-1)+attrs[...,4:7].square().sum(-1)).mean(-1).sqrt().clamp_min(1e-4)
    out=centers.new_full((len(centers),),float('inf'))
    for word in route.unique().tolist():
        ci=(route==word).nonzero().flatten();hi=(oldroute==word).nonzero().flatten()
        if not len(hi):continue
        hc=history['gs_center'][hi].float();ha=history['gs_attributes'][hi].float()
        hr=((ha[...,:3]-hc[:,None]).square().sum(-1)+ha[...,4:7].square().sum(-1)).mean(-1).sqrt().clamp_min(1e-4)
        for chunk in ci.split(128):
            dist=torch.cdist(centers[chunk],hc)/(radius[chunk,None]+hr[None])
            out[chunk]=dist.amin(-1)
    return out


def residual_map(render,rgb,depth,confidence,cfg):
    alpha=render['alpha'][0].clamp(0,1);rd=render['depth'][0]
    color=(render['rgb'][0].clamp(0,1)-rgb).abs().mean(1,keepdim=True)
    reliable=torch.isfinite(depth)&(depth>.01)&torch.isfinite(confidence)&(confidence>=confidence_cutoff(confidence))
    valid_render=reliable&torch.isfinite(rd)&(rd>.01)&(alpha>.05)
    d=torch.where(valid_render,torch.log(rd.clamp_min(.01)/depth.clamp_min(.01)).abs(),torch.zeros_like(rd))
    need=torch.maximum(torch.maximum(color/cfg.rgb_scale,d/cfg.depth_log_scale),(1-alpha)/cfg.uncovered_scale).clamp(0,4)
    return need,dict(rgb_l1=float(color.mean()),depth_log_error=float(d.sum()/reliable.sum().clamp_min(1)),mean_alpha=float(alpha.mean()))


def dynamic_select(scores,protected,f,route,cfg):
    """Residual threshold plus diminishing coverage; no admission quota."""
    score=scores.cpu().numpy();keep=protected.cpu().numpy().copy();routes=route.cpu().numpy()
    pts=f['points'].reshape(len(score),-1,2).cpu().numpy();z=f['z'].cpu().numpy();w=f['weight'].cpu().numpy()
    # Per-frame camera-Z layers prevent suppressing different surfaces. Include
    # route so overlapping different IDs/Stuff do not consume each other's need.
    order=np.argsort(-score,kind='stable');ledger={};rejected_duplicate=0
    for i in order:
        if keep[i] or not np.isfinite(score[i]) or score[i]<cfg.threshold:continue
        valid=w[i]>0
        if not valid.any():continue
        xy=np.floor(pts[i,valid]/cfg.tile).astype(np.int64)
        layers=np.floor(np.log(np.maximum(z[i,valid],.01))/cfg.depth_bin).astype(np.int64)
        keys=np.stack((xy[:,0],xy[:,1],layers),-1)
        unique,inverse=np.unique(keys,axis=0,return_inverse=True)
        weights=np.bincount(inverse,weights=w[i,valid],minlength=len(unique))
        labels=[(int(routes[i]),int(a),int(b),int(c)) for a,b,c in unique]
        remaining=np.array([1-ledger.get(k,0.) for k in labels])
        gain=float((weights*remaining).sum()/max(weights.sum(),1e-12))
        if score[i]*gain<cfg.threshold:rejected_duplicate+=1;continue
        keep[i]=True
        for key,weight in zip(labels,weights):
            old=ledger.get(key,0.);ledger[key]=1-(1-old)*math.exp(-float(weight)/(cfg.tile**2))
    return torch.as_tensor(keep,device=scores.device),rejected_duplicate


class Admission:
    def __init__(self,cfg=None,quotas=None):
        self.cfg=cfg or AdmissionConfig();self.quotas=quotas;self.reset()
        if self.cfg.mode not in ['all','random','geometry','error_before','error_after']:raise ValueError('Unknown admission mode')
        if self.cfg.threshold<0:raise ValueError('Threshold must be nonnegative')
    def reset(self):self.frame=0;self.rng=np.random.default_rng(self.cfg.seed)

    @torch.no_grad()
    def apply(self,model,before,updated,image,geometry,K,new_object_ids=()):
        start=time.perf_counter();current=updated[-1];n=len(current['tokens']);cfg=self.cfg
        stats=dict(admitted_tokens=n,rejected_tokens=0,admission_history_renders=0,admission_projection_calls=0,budget_overflow=0,duplicate_rejections=0)
        if not before or cfg.mode=='all':
            self.frame+=1;stats['admission_seconds']=time.perf_counter()-start
            return updated,stats
        old={k:torch.cat([r[k] for r in before]) for k in current}
        hist={k:torch.cat([r[k] for r in updated[:-1]]) for k in current}
        route,protected,reasons=route_info(current['channels'],old['channels'],model.c.id_slots,cfg.route_confidence,cfg.route_margin)
        stats.update(reasons)
        # Independent sigmoid membership can associate a parent to several
        # accepted IDs. Protect significant support for EVERY newly assigned
        # ID, even when another ID or Stuff is the dominant route.
        new_ids=sorted(new_object_ids)
        if new_ids:
            new_support=current['channels'][:,new_ids].amax(-1)>=cfg.route_confidence
            protected=protected|new_support;stats['new_ID_membership_protected']=int(new_support.sum())
        # Only current RGB and causally predicted camera/depth/confidence enter.
        rgb=image.float();depth,conf=context_depth_targets(geometry,rgb.shape[-1],detach=True);depth=depth[0];conf=conf[0]
        camera=geometry['c2w'][0,0];intrinsics=K[0,0]
        gs=model.reconstruction.decode_tokens(current['tokens'][None],current['color_tokens'][None],current['anchors'][None],current['radii'][None])[0]
        f=footprints(gs,camera,intrinsics,rgb,depth,conf,model.c.children);stats['admission_projection_calls']=1
        # Unseen, occluded, nearly transparent or unprojectable support is kept
        # conservatively. It is not evidence that history explains the token.
        unsupported=(f['weight'].sum(-1)<cfg.support_floor)|(~torch.isfinite(f['weight']).all(-1))|(f['opacity']<.01)
        protected=protected|unsupported;stats['unsupported_protected']=int(unsupported.sum());stats['protected_tokens']=int(protected.sum())
        score=None
        if cfg.mode in ['error_before','error_after']:
            maps={};diagnostics={}
            phases=['before','after'] if cfg.diagnostic_before_after else [cfg.mode.split('_')[1]]
            for phase in phases:
                history=before if phase=='before' else updated[:-1]
                scene=decode_records(model.reconstruction,history,model.c.children)
                # One feature channel suffices for true joint Gaussian alpha.
                rendered=model.renderer(scene['gaussians'],scene['gaussians'].new_ones((1,scene['gaussians'].shape[1],1)),geometry['c2w'],K)
                maps[phase],diagnostics[phase]=residual_map(rendered,rgb,depth,conf,cfg);stats['admission_history_renders']+=1
                stats.update({'history_'+phase+'_'+k:v for k,v in diagnostics[phase].items()})
            score=score_footprints(f,maps[cfg.mode.split('_')[1]])
        elif cfg.mode=='geometry':score=geometry_scores(current,hist,route,historical_routes(old['channels'],cfg.route_confidence,cfg.route_margin))
        elif cfg.mode=='random':score=torch.as_tensor(self.rng.random(n),device=gs.device,dtype=torch.float32)
        if cfg.mode=='error_after':
            keep,duplicate=dynamic_select(score,protected,f,route,cfg);stats['duplicate_rejections']=duplicate
        else:
            if self.quotas is None:raise ValueError('Comparison arm requires the declared dynamic budget replay')
            target=int(self.quotas[self.frame]);keep=protected.clone();available=(~keep).nonzero().flatten()
            number=max(0,min(len(available),target-int(keep.sum())))
            if number:
                chosen=available[torch.argsort(score[available],descending=True,stable=True)[:number]];keep[chosen]=True
            stats['budget_target']=target;stats['budget_overflow']=max(0,int(keep.sum())-target)
        stats.update(admitted_tokens=int(keep.sum()),rejected_tokens=int((~keep).sum()),score_mean=float(torch.nan_to_num(score,posinf=0.).mean()),admission_seconds=time.perf_counter()-start)
        retained=[{k:v[keep] for k,v in current.items()}] if keep.any() else []
        self.last_keep=keep.detach().clone()
        self.frame+=1
        return updated[:-1]+retained,stats
