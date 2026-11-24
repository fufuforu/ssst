"""Context-only sparse competitive assignment. No renderer or GT dependency."""
import math
import time
import types
import torch
from torch import nn
from torch.nn import functional as F

DEFAULTS = dict(enabled=True, assignment_knn=8, assignment_temperature=.25,
    descriptor_dim=64, position_residual_ratio=.25, max_observations=8192,
    voxel_scene_ratio=.005, reliability_radius_ratio=2., zero_init_residual=True,
    predict_position_residual=True, predict_scale_residual=True,
    predict_rotation_residual=True, predict_opacity_residual=True, predict_color_residual=False)


def observations(omega, anchor):
    """Metric Omega points are in public units; native anchors use 4x public units.

    One representative per scene-relative voxel suppresses repeated views. Sorted
    voxel order and evenly spaced selection are deterministic. Confidence is an
    empirical mid-rank (not a calibrated probability); ties have equal weight.
    """
    cfg=anchor['config']; batches=[]
    for b in range(len(anchor['mu'])):
        x=omega['points'][b].reshape(-1,3).detach().float()*4
        c=omega['confidence'][b].reshape(-1).detach().float()
        d=omega['depth'][b].reshape(-1).detach().float()
        good=torch.isfinite(x).all(-1)&torch.isfinite(c)&torch.isfinite(d)&(d>=.015)&(d<=15)
        x=x[good];c=c[good]
        if not len(x):batches.append((x,c));continue
        ell=(anchor['mu'][b]-anchor['mu'][b].mean(0)).square().sum(-1).mean().sqrt().clamp_min(.2)
        cell=torch.floor(x/(ell*cfg['voxel_scene_ratio'])).long()
        _,inverse=torch.unique(cell,dim=0,sorted=True,return_inverse=True)
        first=torch.full((int(inverse.max())+1,),len(x),device=x.device,dtype=torch.long)
        first.scatter_reduce_(0,inverse,torch.arange(len(x),device=x.device),reduce='amin')
        if len(first)>cfg['max_observations']:
            first=first[torch.linspace(0,len(first)-1,cfg['max_observations'],device=x.device).long()]
        x=x[first];c=c[first]
        unique,inv,count=torch.unique(c,sorted=True,return_inverse=True,return_counts=True)
        mid=(count.cumsum(0)-.5*count).float()/len(c)
        q=mid[inv].clamp_min(.05)
        if len(unique)==1:q=torch.ones_like(c)
        batches.append((x,q))
    return batches


def knn_indices(x, centers, k):
    # Exact spatial-tree search, O(G log G + L log G), no LxG distance tensor.
    # CPU index transfer is intentional and profiled; no silent gradient detach
    # of the distances/statistics, which are reconstructed below.
    from scipy.spatial import cKDTree
    _,idx=cKDTree(centers.detach().cpu().double().numpy()).query(x.detach().cpu().double().numpy(),k=k,workers=1)
    return torch.as_tensor(idx,device=centers.device,dtype=torch.long).reshape(len(x),k)


def responsibility(centers, radius, obs, q, cfg):
    n=len(centers);k=min(cfg['assignment_knn'],n);eps=1e-8
    tick=time.perf_counter();idx=knn_indices(obs,centers,k) if len(obs) else torch.empty((0,k),device=centers.device,dtype=torch.long)
    knn_seconds=time.perf_counter()-tick;tick=time.perf_counter()
    v=obs[:,None]-centers[idx]
    d=v.square().sum(-1)
    denom=d[:,-1:].detach().clamp_min(eps)
    w=(-d/(cfg['assignment_temperature']*denom+eps)).softmax(-1)
    nearest_radius=radius[idx[:,0]].detach().clamp_min(1e-6)
    reliability=torch.exp(-d[:,0]/(cfg['reliability_radius_ratio']*nearest_radius).square().clamp_min(eps))
    weights=w*(q*reliability)[:,None]
    def scatter(value):
        return torch.zeros((n,value.shape[-1]),device=centers.device,dtype=centers.dtype).index_add(0,idx.reshape(-1),value.reshape(-1,value.shape[-1]))
    mass=scatter(weights[...,None]);valid=mass>eps
    mean=scatter(weights[...,None]*v)/mass.clamp_min(eps)
    # Central second moment avoids cancellation of E[vv]-E[v]E[v].
    delta=v-mean[idx];six=torch.stack([delta[...,0]**2,delta[...,1]**2,delta[...,2]**2,delta[...,0]*delta[...,1],delta[...,0]*delta[...,2],delta[...,1]*delta[...,2]],-1)
    cov=scatter(weights[...,None]*six)/mass.clamp_min(eps)
    ess=mass.square()/(scatter(weights.square()[...,None])+eps)
    entropy=-(w*w.clamp_min(eps).log()).sum(-1)/math.log(max(k,2))
    h=scatter(weights[...,None]*entropy[:,None,None])/mass.clamp_min(eps)
    r=radius[:,None].clamp_min(1e-6)
    descriptor=torch.cat((torch.log1p(mass*n/max(len(obs),1)),(mean/r).clamp(-4,4),(cov/r.square()).clamp(-16,16),torch.log1p(ess),h,valid.float()),-1)
    descriptor=torch.where(valid,descriptor,torch.zeros_like(descriptor))
    # Continuous support gate, zero for empty support. Does not impose opacity.
    gate=torch.where(valid,mass/(mass+max(len(obs),1)/n),torch.zeros_like(mass))
    state=dict(observations=obs,confidence=q,mass=mass,ess=ess,competition=h,valid=valid,nearest_distance=d[:,0].sqrt(),assignment_distance=d.sqrt(),reliability=reliability,weights=w,effective_weights=weights,indices=idx,gate=gate,descriptor=descriptor,knn_seconds=knn_seconds)
    if centers.is_cuda:torch.cuda.synchronize(centers.device)
    state['scatter_seconds']=time.perf_counter()-tick
    return descriptor,gate,state


def quaternion_product(a,b):
    aw,ax,ay,az=a.unbind(-1);bw,bx,by,bz=b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw),-1)


class Conditioning(nn.Module):
    def __init__(self,width,children,cfg):
        super().__init__();self.cfg=dict(DEFAULTS,**cfg);self.child_count=children;self.disabled=False;self.last=[]
        self.parent=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64))
        self.child=nn.Embedding(children,16)
        self.encoder=nn.Sequential(nn.Linear(13,64),nn.GELU(),nn.Linear(64,64))
        assert not self.cfg['predict_color_residual'] and self.cfg['zero_init_residual']
        self.fuse=nn.Sequential(nn.Linear(64+16+64+10,96),nn.GELU(),nn.Linear(96,96),nn.GELU())
        self.head=nn.Linear(96,10)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,base,tokens,raw,alpha_raw,mu,radius,omega):
        if self.disabled:return base
        cfg=self.cfg;b,t,_=tokens.shape;j=self.child_count
        assert base.shape==(b,t*j,23) and raw.shape==(b,t,j,10)
        assert torch.isfinite(base).all()
        obs=observations(omega,dict(mu=mu,config=cfg));out=[];self.last=[]
        parent=self.parent(tokens.float())[:,:,None].expand(-1,-1,j,-1).reshape(b,t*j,64)
        child=self.child.weight[None,None].expand(b,t,-1,-1).reshape(b,t*j,16)
        for a in range(b):
            r=radius[a].repeat_interleave(j).float();center=base[a,:,:3].float()
            desc,gate,state=responsibility(center,r,*obs[a],cfg)
            resp=self.encoder(desc)
            feature=torch.cat((parent[a],child[a],resp,raw[a].reshape(-1,10).float().clamp(-16,16)),-1)
            residual=self.head(self.fuse(feature))*gate
            dp=cfg['position_residual_ratio']*residual[:,:3].tanh()*r[:,None] if cfg['predict_position_residual'] else torch.zeros_like(center)
            ds=residual[:,3:6].tanh() if cfg['predict_scale_residual'] else torch.zeros_like(center)
            dr=residual[:,6:9].tanh() if cfg['predict_rotation_residual'] else torch.zeros_like(center)
            da=residual[:,9:10] if cfg['predict_opacity_residual'] else torch.zeros_like(residual[:,9:10])
            # Keep exact identity at zero; scale cap uses original preactivation.
            logscale=raw[a].reshape(-1,10)[:,3:6].float()-self.scale_shift
            scale=base[a,:,4:7]*torch.exp((logscale+ds).clamp(max=math.log(self.scale_cap))-logscale.clamp(max=math.log(self.scale_cap)))
            dq=F.normalize(torch.cat((torch.ones_like(dr[:,:1]),dr),-1),dim=-1)
            rot=quaternion_product(dq,base[a,:,7:11])
            alpha=base[a,:,3:4]+(torch.sigmoid(alpha_raw[a].float()-2+da)-torch.sigmoid(alpha_raw[a].float()-2))
            result=torch.cat((center+dp,alpha,scale,rot,base[a,:,11:]),-1)
            # Explicit fallback preserves exact base including unsupported quaternion.
            result=torch.where(state['valid'],result,base[a])
            assert torch.isfinite(result).all()
            if not hasattr(self,'identity_verified') and self.training:
                assert torch.equal(result,base[a]),'Zero-initialized RCGG changed baseline output'
                self.identity_verified=True
            out.append(result)
            state.update(position_delta=dp,scale_log_delta=ds,rotation_delta=dr,opacity_delta=alpha-base[a,:,3:4],radius=r,base=base[a],final=result)
            self.last.append({k:v.detach() if torch.is_tensor(v) else v for k,v in state.items()})
        return torch.stack(out)


def install(model,cfg):
    from sprecon.budget_variant import install as baseline_install
    baseline_install(model,cfg)
    rcfg=cfg.get('responsibility_conditioning',{})
    if not rcfg.get('enabled',False):return model
    native=model.core.reconstruction
    assert native.opt.num_gs_tokens==4096 and native.opt.num_gaussians_per_token==16
    # Preserve all original initialization/RNG streams.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20261124)
        native.rcgg=Conditioning(native.opt.enc_embed_dim,16,rcfg)
    native.rcgg.scale_shift=native.non_rgb_activation_head.scale_shift
    native.rcgg.scale_cap=native.non_rgb_activation_head.scale_cap
    native.rcgg.to(next(native.parameters()).device)
    native.rcgg.disabled=bool(cfg.get('rcgg_residual_disabled',False))
    decode=native._decode_partial_gaussians_at;activate=native._activate_post_output;forward=native.forward_decoder
    def capture(self,tokens,mu,radius):
        value=decode(tokens,mu,radius)
        raw=self.non_rgb_activation_head.deconv(tokens).reshape(*tokens.shape[:2],16,10)
        self._rcgg_inputs=(tokens,raw,mu,radius)
        return value
    def capture_alpha(self,raw):
        self._rcgg_alpha=raw[...,self.color_dim:self.color_dim+1]
        return activate(raw)
    def conditioned(self,latent):
        base=forward(latent);tokens,raw,mu,radius=self._rcgg_inputs
        try:
            with torch.autocast(base.device.type,enabled=False):
                return self.rcgg(base,tokens,raw,self._rcgg_alpha,mu,radius,self.anchor_seed['omega'])
        finally:
            del self._rcgg_inputs,self._rcgg_alpha
    native._decode_partial_gaussians_at=types.MethodType(capture,native)
    native._activate_post_output=types.MethodType(capture_alpha,native)
    native.forward_decoder=types.MethodType(conditioned,native)
    return model
