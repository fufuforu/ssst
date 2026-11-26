# SPDX-License-Identifier: Apache-2.0
import math
import torch
from torch import nn
from torch.nn import functional as F
from .layers import Block, run_block


class FullSceneDecoder(nn.Module):
    """Shared per-token heads; output ALWAYS regenerated from all current latents.

    Production native blocks may be attached by the A2 factory, with an explicit
    native KV projector. Compact configuration executes this identical outer
    decoder and head path for CPU lifecycle tests.
    """
    def __init__(self,c):
        super().__init__();self.c=c;d=c.decoder_dim
        self.input=nn.Linear(c.recurrent_dim,d);self.context=nn.Linear(c.recurrent_dim,d)
        self.anchor_content=nn.Sequential(nn.Linear(7,d),nn.GELU(),nn.Linear(d,d))
        self.slot=nn.Embedding(c.max_spatial_tokens,d);self.color_slot=nn.Embedding(c.max_spatial_tokens,d)
        nn.init.normal_(self.slot.weight,std=.01);nn.init.zeros_(self.color_slot.weight)
        self.blocks=nn.ModuleList([Block(d,c.heads) for _ in range(c.decoder_blocks)])
        self.appearance=nn.Linear(c.semantic_dim,d)
        self.non_rgb=nn.Linear(d,16*10);self.post=nn.Linear(d,16*13)
        nn.init.normal_(self.non_rgb.weight,std=.002);nn.init.zeros_(self.non_rgb.bias)
        # Native head rotations have no identity addition; new untrained head
        # receives identity bias, while migration later copies trained biases.
        with torch.no_grad():self.non_rgb.bias.reshape(16,10)[:,6]=1
        self.native_kv=None;self.native_color_blocks=None
        self.native_color_kv=None;self.post_patch=None

    def forward(self,spatial,frame):
        c=self.c;xyz=spatial.anchor_centers;radius=spatial.anchor_radii
        origin=xyz.mean(1,keepdim=True);ell=(xyz-origin).square().sum(-1).mean(1,keepdim=True).sqrt().clamp_min(.05)
        # A2 native coordinates are 4x public units. Content is scale invariant.
        rgb=spatial.appearance_features[...,:3].sigmoid()
        content=torch.cat(((xyz-origin)/ell[:,:,None],radius/ell[:,:,None],rgb),-1)
        token=self.input(spatial.latent_tokens)+self.slot(spatial.token_ids)+self.anchor_content(content)
        context=self.context(torch.cat((spatial.latent_tokens,frame),1))
        keys=values=None
        if self.native_kv is not None:keys,values=self.native_kv._encode_to_kv(context)
        for block in self.blocks:
            token=run_block(block,(token,keys,values) if keys is not None else (token,context),c.checkpoint_blocks)
        raw=self.non_rgb(token).reshape(*token.shape[:2],16,10).float()
        pos=xyz[:,:,None]+radius[:,:,None]*raw[...,:3]
        # Exact A2 native activation, with scales converted from native to public.
        cap=c.scale_cap;shift=1-math.log(cap)
        scale=(raw[...,3:6]-shift).clamp(max=math.log(cap)).exp()*.25
        quat=F.normalize(raw[...,6:10],dim=-1,eps=1e-8)
        # Explicitly handle an exactly-zero untrained quaternion.
        identity=torch.zeros_like(quat);identity[...,0]=1
        quat=torch.where((raw[...,6:10].norm(dim=-1,keepdim=True)>1e-8),quat,identity)
        color_token=token+self.appearance(spatial.appearance_features)+self.color_slot(spatial.token_ids)
        if self.native_color_blocks is not None:
            k,v=self.native_color_kv(context)
            for block in self.native_color_blocks:
                color_token=run_block(block,(color_token,k,v),c.checkpoint_blocks)
        post=self.post(color_token).reshape(*token.shape[:2],16,13).float()
        dc=(.5*post[...,:3].tanh())/.28209479177387814
        rest=c.sh_rest_scale*post[...,3:12].tanh()
        alpha=(post[...,12:13]-2).sigmoid()
        gs=torch.cat((pos,alpha,scale,quat,dc,rest),-1).flatten(1,2)
        return gs,token
