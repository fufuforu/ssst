"""All inputs are Context predictions. No camera/GT batch argument is accepted."""
import torch
from torch import nn
from torch.nn import functional as F

def observation_maps(rgb,render,c2w,k):
 b,v,_,h,w=rgb.shape;assert b==1 and v==2
 y,x=torch.meshgrid(torch.arange(h,device=rgb.device)+.5,torch.arange(w,device=rgb.device)+.5,indexing='ij')
 ray=torch.stack(((x-k[0,:,2,None,None])/k[0,:,0,None,None],(y-k[0,:,3,None,None])/k[0,:,1,None,None],torch.ones((v,h,w),device=rgb.device)),-1)
 direction=F.normalize(torch.einsum('vij,vhwj->vhwi',c2w[0,:,:3,:3],ray),dim=-1)
 origin=c2w[0,:,None,None,:3,3]/.15/10
 moment=torch.linalg.cross(origin.expand_as(direction),direction,dim=-1)
 prediction=render['images_pred'].clamp(0,1);depth=render['depths_pred'];alpha=render['alphas_pred']
 maps=torch.cat((rgb,prediction,rgb-prediction,(depth/.15/10).clamp(0,10),alpha,torch.cat((direction,moment),-1).permute(0,3,1,2)[None]),2)
 return maps.detach(),depth.detach(),alpha.detach()

def project(g,cam,k,h,w):
 # cam is renderer's transposed world-to-camera; pixel coordinates have +.5 centers.
 xyz=torch.cat((g[0,:,:3],torch.ones_like(g[0,:,:1])),1)@cam[0]
 z=xyz[...,2];safe=z.clamp_min(1e-6);u=xyz[...,0]/safe*k[0,:,0,None]+k[0,:,2,None];v=xyz[...,1]/safe*k[0,:,1,None]+k[0,:,3,None]
 grid=torch.stack((2*u/w-1,2*v/h-1),-1)[:,:,None]
 valid=(z>.015)&(z<15)&(u>=0)&(u<w)&(v>=0)&(v<h)
 return grid,z,valid

def lift(feature,g,cam,k,depth,alpha):
 h,w=feature.shape[-2:];grid,z,valid=project(g,cam,k,h,w)
 def sample(t):return F.grid_sample(t[0] if t.ndim==5 else t,grid,align_corners=False,padding_mode='zeros')[:,:,:,0].transpose(1,2)
 f=sample(feature);d=sample(depth)[...,0];a=sample(alpha)[...,0]
 weight=valid.float()*a.clamp(0,1)*torch.exp(-abs(z-d)/(.0075+.02*d.clamp_min(0)))
 total=weight.sum(0);normalized=weight/total.clamp_min(1e-8)
 pooled=(f*normalized[...,None]).sum(0)
 extra=torch.stack(((normalized*(z-d).clamp(-.15,.15)/.15).sum(0),(weight>1e-4).float().mean(0)),1)
 return torch.cat((pooled,extra),1)[None],(total>1e-6).float()[None,:,None]

def conditions(pred):
 state=pred['states'][-1]
 return dict(q=state['q'].detach(),membership=pred['gaussian_membership'].detach(),p_class=pred['p_class'].detach(),centers=state['c'].detach(),scales=state['s'].detach(),things=pred['num_thing_queries'])

class Refiner(nn.Module):
 def __init__(self,understanding):
  super().__init__();self.understanding=bool(understanding)
  self.encoder=nn.Sequential(nn.Conv2d(17,32,3,padding=1),nn.GroupNorm(4,32),nn.GELU(),nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.GELU(),nn.Conv2d(32,32,3,padding=1),nn.GELU())
  self.query_projection=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,32),nn.GELU())
  # local32 + depth discrepancy + visibility, GS23, semantic71.
  self.mlp=nn.Sequential(nn.Linear(34+23+71,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,7))
  nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)
 def semantic(self,g,local,visible,s):
  s={k:v.detach() if torch.is_tensor(v) else v for k,v in s.items()};q=s['q'];m=s['membership'];n=s['things'];confidence=torch.cat((1-s['p_class'][...,-1],torch.ones_like(q[:,n:,0])),1)
  assert confidence.shape==q.shape[:2]
  score=m*confidence[:,None];value,index=score.topk(min(2,score.shape[-1]),dim=-1);sparse=torch.zeros_like(score).scatter(-1,index,value)
  ownership=sparse/sparse.sum(-1,keepdim=True).clamp_min(1e-8)
  feature=ownership@self.query_projection(q)
  weight=ownership*visible;pooled=weight.transpose(1,2)@local[...,:32]/weight.sum(1)[...,None].clamp_min(1e-6);object_residual=ownership@pooled
  c=s['centers'];scale=s['scales'].clamp_min(.0015)
  # Gather only top2 geometry, avoiding a65536 x512 x3 temporary on24GB cards.
  cp=torch.cat((c,torch.zeros_like(q[:,n:,:3])),1);sp=torch.cat((scale,torch.ones_like(q[:,n:,:3])),1)
  assigned_c=cp[0,index[0]][None];assigned_s=sp[0,index[0]][None];mix=(value/value.sum(-1,keepdim=True).clamp_min(1e-8))[:,:,:,None]*(index<n)[:,:,:,None]
  rel=(mix*((g[:,:,:3,None].transpose(2,3)-assigned_c)/assigned_s).clamp(-8,8)).sum(2)
  size=(mix*torch.log(assigned_s/.15).clamp(-8,8)).sum(2)
  return torch.cat((feature,object_residual,rel,size,score.max(-1,keepdim=True).values),-1)*float(self.understanding)
 def forward(self,g,maps,cam,k,depth,alpha,s):
  g=g.detach();encoded=self.encoder(maps.detach().flatten(0,1));local,visible=lift(encoded,g,cam.detach(),k.detach(),depth.detach(),alpha.detach())
  state=torch.cat(((g[...,:3]/.15/10).clamp(-10,10),g[...,3:4],torch.log((g[...,4:7]/.15).clamp_min(1e-6)).clamp(-12,5),g[...,7:11],g[...,11:].clamp(-8,8)),-1)
  semantic=self.semantic(g,local,visible,s);raw=self.mlp(torch.cat((local,state,semantic),-1));d=torch.tanh(raw)
  xyz=g[...,:3]+d[...,:3]*g[...,4:7].amax(-1,keepdim=True).clamp(.0015,.015)*visible
  a=g[...,3:4];e=torch.expm1(d[...,3:4]*visible);opacity=a+a*(1-a)*e/(1+a*e)
  dc=g[...,11:14]+(.1/.28209479177387814)*d[...,4:7]*visible
  out=torch.cat((xyz,opacity,g[...,4:11],dc,g[...,14:]),-1)
  return out,dict(visible_fraction=visible.mean().detach(),semantic_rms=semantic.square().mean().sqrt().detach(),xyz_update_m=(out[...,:3]-g[...,:3]).norm(dim=-1).mean().detach()/.15,color_update=(out[...,11:14]-g[...,11:14]).abs().mean().detach(),opacity_update=(out[...,3]-g[...,3]).abs().mean().detach())
