# SPDX-License-Identifier: Apache-2.0
"""Own implementation; no S2Tok source copied. SDPA supports train/eval same path."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Attention(nn.Module):
    def __init__(self,dim,heads):
        super().__init__();self.heads=heads;self.q=nn.Linear(dim,dim);self.kv=nn.Linear(dim,2*dim)
        self.qnorm=nn.LayerNorm(dim//heads);self.knorm=nn.LayerNorm(dim//heads);self.out=nn.Linear(dim,dim)
    def forward(self,q,kv):
        b,n,d=q.shape;h=self.heads
        query=self.qnorm(self.q(q).reshape(b,n,h,d//h).transpose(1,2))
        k,v=self.kv(kv).reshape(b,-1,2,h,d//h).permute(2,0,3,1,4).unbind(0)
        value=F.scaled_dot_product_attention(query,self.knorm(k),v)
        return self.out(value.transpose(1,2).reshape(b,n,d))


class Block(nn.Module):
    def __init__(self,dim,heads):
        super().__init__();self.nq=nn.LayerNorm(dim);self.nk=nn.LayerNorm(dim)
        self.cross=Attention(dim,heads);self.ns=nn.LayerNorm(dim);self.self_attention=Attention(dim,heads)
        self.nf=nn.LayerNorm(dim);self.ff=nn.Sequential(nn.Linear(dim,2*dim),nn.GELU(),nn.Linear(2*dim,dim))
    def forward(self,q,context):
        q=q+self.cross(self.nq(q),self.nk(context))
        q=q+self.self_attention(self.ns(q),self.ns(q))
        return q+self.ff(self.nf(q))


class RecurrentBlock(nn.Module):
    def __init__(self,dim,heads):
        super().__init__();self.frame=Block(dim,heads);self.scene=Block(dim,heads)
        self.position=nn.Sequential(nn.Linear(4,dim),nn.GELU(),nn.Linear(dim,dim))
    def forward(self,frame,scene,xyz,radius):
        if scene.shape[1]:
            center=xyz.mean(1,keepdim=True);scale=(xyz-center).square().sum(-1).mean(1,keepdim=True).sqrt().clamp_min(.05)
            position=self.position(torch.cat(((xyz-center)/scale[:,:,None],radius/scale[:,:,None]),-1))
            scene=self.scene(scene+position,frame)
            frame=self.frame(frame,scene)
        else:frame=self.frame(frame,frame)
        return frame,scene


def run_block(module,args,enabled):
    if enabled and torch.is_grad_enabled() and any(x.requires_grad for x in args if torch.is_tensor(x)):
        return checkpoint(module,*args,use_reentrant=False)
    return module(*args)


class AllAdmission(nn.Module):
    def forward(self,features,xyz,radius,appearance,source_ids,old_count,capacity):
        count=min(features.shape[1],max(0,capacity-old_count))
        return (x[:,:count] for x in (features,xyz,radius,appearance,source_ids))


def rotation_6d(raw):
    first=F.normalize(raw[...,:3],dim=-1,eps=1e-6)
    second=F.normalize(raw[...,3:]-(first*raw[...,3:]).sum(-1,keepdim=True)*first,dim=-1,eps=1e-6)
    return torch.stack((first,second,torch.cross(first,second,dim=-1)),-1)


def project_points(xyz,c2w,intrinsics,height,width):
    camera=(xyz-c2w[:,:3,3][:,None])@c2w[:,:3,:3]
    depth=camera[...,2]
    xy=camera[...,:2]/depth.clamp_min(1e-6)[...,None]
    pixel=xy*intrinsics[:,None,:2]+intrinsics[:,None,2:]
    grid=torch.stack((2*(pixel[...,0]+.5)/width-1,2*(pixel[...,1]+.5)/height-1),-1)
    valid=(depth>1e-5)&(grid.abs()<=1).all(-1)&torch.isfinite(grid).all(-1)
    return grid,valid,depth
