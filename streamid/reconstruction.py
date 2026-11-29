"""Per-frame geometry anchors and the existing QuerySplat decoder blocks.

B*T is a batch axis throughout: reconstruction has no temporal scene state.
Only feature content is normalized; output XYZ stays in StreamVGGT's gauge.
"""
import math
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .anchors import seed_anchors
from .vendor.querysplat.enc_dec import EncDecBackbone


class Reconstruction(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d = c.reconstruction_dim
        self.layer_norms = nn.ModuleList([nn.LayerNorm(c.feature_dim) for _ in range(4)])
        self.layer_logits = nn.Parameter(torch.zeros(4))
        self.feature_adapter = nn.Sequential(nn.Linear(c.feature_dim,d), nn.GELU(), nn.LayerNorm(d))
        self.slot = nn.Parameter(torch.randn(c.tokens_per_frame,d)*.01)
        self.anchor_content = nn.Sequential(nn.Linear(7,d),nn.GELU(),nn.Linear(d,d))
        self.anchor_visual = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d))
        self.backbone = EncDecBackbone(SimpleNamespace(enc_embed_dim=d,
            enc_num_heads=c.reconstruction_heads, mlp_ratio=4., dec_depth=c.reconstruction_layers,
            gs_token_std=.01))
        self.geometry_head = nn.Linear(d,c.children*10)
        self.appearance_head = nn.Linear(d,c.children*13)
        patch=min(c.rgb_patch_size,c.image_size)
        self.rgb_patch=nn.Conv2d(3,d,patch,stride=patch)
        self.ray_patch=nn.Conv2d(6,d,patch,stride=patch)
        self.rgb_norm=nn.LayerNorm(d)
        self.ray_norm=nn.LayerNorm(d)
        self.color_slot=nn.Parameter(torch.zeros(c.tokens_per_frame,d))
        self.color_backbone=EncDecBackbone(SimpleNamespace(enc_embed_dim=d,
            enc_num_heads=c.reconstruction_heads,mlp_ratio=4.,dec_depth=c.color_layers,gs_token_std=.01))
        nn.init.normal_(self.geometry_head.weight,std=.002)
        nn.init.zeros_(self.geometry_head.bias)
        with torch.no_grad():
            self.geometry_head.bias.reshape(c.children,10)[:,6]=1

    def forward(self, geometry):
        c = self.c
        points = geometry['points']
        b,t,h,w,_ = points.shape
        features = sum(weight*norm(x.float()) for weight,norm,x in
            zip(self.layer_logits.softmax(0), self.layer_norms, geometry['features']))
        context = self.feature_adapter(features.flatten(0,1))
        # Fixed image sites avoid discrete FPS rank/set jumps between parallel
        # and cached FP32 execution; XYZ/radii remain geometry-guided.
        mu,radius,color,source = seed_anchors(points.reshape(b*t,1,h,w,3),
            geometry['confidence'].reshape(b*t,1,h,w), geometry['rgb'].reshape(b*t,1,3,h,w),
            c.tokens_per_frame, return_source_indices=True, sampling=c.anchor_sampling)
        gh,gw = geometry['grid']
        xy = torch.stack(((source%w+.5)*2/w-1,(source//w+.5)*2/h-1),-1)
        spatial = context.transpose(1,2).reshape(b*t,-1,gh,gw)
        sampled = F.grid_sample(spatial,xy[:,None],padding_mode='border',align_corners=False)[:,:,0].transpose(1,2)
        center = mu.mean(1,keepdim=True)
        ell = (mu-center).square().sum(-1).mean(1,keepdim=True).sqrt().clamp_min(.05)
        content = torch.cat(((mu-center)/ell[...,None],(radius/ell)[...,None],color),-1)
        tokens = self.slot[None] + self.anchor_content(content) + self.anchor_visual(sampled)
        keys,values = self.backbone._encode_to_kv(context)
        for block in self.backbone.decoder_blocks:
            if c.checkpoint_blocks and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block,tokens,keys,values,use_reentrant=False)
            else:
                tokens = block(tokens,keys,values)
        # Decode each frame exactly once; children are contiguous within parent.
        raw = self.geometry_head(tokens).reshape(b*t,c.tokens_per_frame,c.children,10).float()
        # Preserve the stable reconstruction branch's separate native RGB/ray
        # conditioning and six color decoder blocks. Object memory never enters.
        rgb=F.interpolate(geometry.get('input_rgb',geometry['rgb']).flatten(0,1),size=(c.image_size,c.image_size),
            mode='bilinear',align_corners=False,antialias=True)
        k=geometry['intrinsics'].flatten(0,1).clone()
        k[:,:2,:]*=c.image_size/h
        camera=geometry['c2w'].flatten(0,1)
        yy,xx=torch.meshgrid(torch.arange(c.image_size,device=rgb.device)+.5,
            torch.arange(c.image_size,device=rgb.device)+.5,indexing='ij')
        pixels=torch.stack((xx,yy,torch.ones_like(xx)),-1)
        directions=torch.einsum('bij,hwj->bhwi',torch.linalg.inv(k),pixels)
        directions=F.normalize(torch.einsum('bij,bhwj->bhwi',camera[:,:3,:3],directions),dim=-1)
        origins=camera[:,:3,3][:,None,None].expand_as(directions)
        plucker=torch.cat((torch.cross(origins,directions,dim=-1),directions),-1).permute(0,3,1,2)
        mean=rgb.new_tensor([.485,.456,.406])[None,:,None,None]
        std=rgb.new_tensor([.229,.224,.225])[None,:,None,None]
        rgb_context=self.rgb_norm(self.rgb_patch((rgb-mean)/std).flatten(2).transpose(1,2))
        rgb_context=rgb_context+self.ray_norm(self.ray_patch(plucker).flatten(2).transpose(1,2))
        color_keys,color_values=self.color_backbone._encode_to_kv(rgb_context)
        color=tokens+self.color_slot[None]
        for block in self.color_backbone.decoder_blocks:
            if c.checkpoint_blocks and self.training and torch.is_grad_enabled():
                color=checkpoint(block,color,color_keys,color_values,use_reentrant=False)
            else:color=block(color,color_keys,color_values)
        post = self.appearance_head(color).reshape(b*t,c.tokens_per_frame,c.children,13).float()
        xyz = mu[:,:,None] + radius[:,:,None,None]*raw[...,:3]
        scale_cap = c.scale_cap
        scale = (raw[...,3:6]-(1-math.log(scale_cap))).clamp(max=math.log(scale_cap)).exp()
        quaternion = raw[...,6:10]
        identity = torch.zeros_like(quaternion); identity[...,0]=1
        quaternion = torch.where(quaternion.norm(dim=-1,keepdim=True)>1e-8,
            F.normalize(quaternion,dim=-1,eps=1e-8),identity)
        dc = .5*post[...,:3].tanh()/.28209479177387814
        rest = c.sh_rest_scale*post[...,3:12].tanh()
        alpha = (post[...,12:13]-2).sigmoid()
        gaussians = torch.cat((xyz,alpha,scale,quaternion,dc,rest),-1).flatten(1,2)
        return dict(tokens=tokens.reshape(b,t,c.tokens_per_frame,-1),
            gaussians=gaussians.reshape(b,t,c.tokens_per_frame*c.children,-1),
            anchors=mu.reshape(b,t,c.tokens_per_frame,3),
            anchor_radii=radius.reshape(b,t,c.tokens_per_frame),
            anchor_source=source.reshape(b,t,c.tokens_per_frame))
