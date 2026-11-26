# SPDX-License-Identifier: Apache-2.0
import math
import torch
from torch import nn
from torch.nn import functional as F
from streaming_v1.layers import run_block


class Decoder(nn.Module):
    def __init__(self,c,native,kv,color_kv):
        super().__init__();self.c=c
        self.input=nn.Linear(c.dim,c.decoder_dim)
        self.context=nn.Linear(c.dim,c.decoder_dim)
        self.slot=nn.Parameter(native.gs_tokens.detach().clone())
        self.color_slot=nn.Parameter(native.post_rgb_gs_tokens.detach().clone())
        self.eye=nn.Parameter(torch.randn(1,1,c.decoder_dim)*.01)
        self.anchor_content=native.anchor_content
        self.blocks=native.enc_dec_backbone.decoder_blocks
        self.color_blocks=native.post_rgb_decoder_blocks
        self.kv=kv;self.color_kv=color_kv
        self.non_rgb=native.non_rgb_activation_head.deconv
        self.color_head=native.post_rgb_delta_head
        self.appearance=nn.Linear(c.semantic_dim,c.decoder_dim)
        for block in self.blocks:
            block._forward_hooks.clear()

    def forward(self,spatial,frame):
        xyz=spatial.anchor_centers;radius=spatial.anchor_radii
        origin=xyz.mean(1,keepdim=True)
        ell=(xyz-origin).square().sum(-1).mean(1,keepdim=True).sqrt().clamp_min(.05)
        content=torch.cat(((xyz-origin)/ell[:,:,None],radius/ell[:,:,None],
                           spatial.appearance_features[...,:3].sigmoid()),-1)
        # token_ids stores per-frame A2 slot identity, not global parent IDs.
        token=self.input(spatial.latent_tokens)+self.slot[spatial.token_ids]+self.anchor_content(content)
        token=torch.cat((self.eye.expand(len(token),-1,-1),token),1)
        context=self.context(torch.cat((spatial.latent_tokens,frame),1))
        k,v=self.kv(context)
        for block in self.blocks:
            # A2 CheckpointBlock already checkpoints its attention/MLP graph.
            token=block(token,k,v)
        token=token[:,1:]
        raw=self.non_rgb(token).reshape(1,-1,16,10).float()
        pos=xyz[:,:,None]+radius[:,:,None]*raw[...,:3]
        shift=1-math.log(self.c.scale_cap)
        scale=(raw[...,3:6]-shift).clamp(max=math.log(self.c.scale_cap)).exp()*.25
        quaternion=F.normalize(raw[...,6:10],dim=-1,eps=1e-8)
        identity=torch.zeros_like(quaternion);identity[...,0]=1
        quaternion=torch.where(raw[...,6:10].norm(dim=-1,keepdim=True)>1e-8,quaternion,identity)
        color=token+self.appearance(spatial.appearance_features)+self.color_slot[spatial.token_ids]
        k,v=self.color_kv(context)
        for block in self.color_blocks:
            color=block(color,k,v)
        output=self.color_head(color).reshape(1,-1,16,13).float()
        dc=.5*output[...,:3].tanh()/.28209479177387814
        rest=self.c.sh_rest_scale*output[...,3:12].tanh()
        alpha=(output[...,12:13]-2).sigmoid()
        return torch.cat((pos,alpha,scale,quaternion,dc,rest),-1).flatten(1,2),token
