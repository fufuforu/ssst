# SPDX-License-Identifier: Apache-2.0
"""Frozen single-frame asset path and compact encoder for same-core unit tests."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def sam_fp32(sam,image):
    # SAM AMG exports floating tensors to NumPy. no_grad does NOT disable an
    # enclosing autocast; explicitly isolate this non-BF16-compatible boundary.
    with torch.no_grad(),torch.autocast(image.device.type,enabled=False):
        return sam(image.float())


class CompactEncoder(nn.Module):
    """Random small encoder for production-core structural tests, not pretrained quality."""
    def __init__(self,c):
        super().__init__();self.c=c;self.conv=nn.Conv2d(3,c.visual_dim,3,padding=1)
        self.semantic=nn.Conv2d(3,c.semantic_dim,3,padding=1);self.calls=0
    def forward(self,image,k):
        self.calls+=1;c=self.c
        features=F.adaptive_avg_pool2d(self.conv(image),(c.patch_grid,c.patch_grid)).flatten(2).transpose(1,2)
        mask=torch.ones(image.shape[-2:],device=image.device,dtype=torch.bool)
        return dict(features=features,depth=image.new_ones(len(image),1,*image.shape[-2:])*.3,
                    semantic_features=self.semantic(image),masks=[mask])


class A2SingleFrameEncoder(nn.Module):
    """No old image input. Frozen Omega single-frame graph, K hook registered once.

    Camera canonicalization of a *single* view does not give global motion; the
    recurrent camera adapter in model.py predicts it from frame+scene tokens.
    Frozen depth provides metric-scale prior, recurrent adapter can refine it.
    """
    def __init__(self,omega,sam,semantic):
        super().__init__();self.omega=omega;self.sam=sam;self.semantic=semantic
        self.calls=0;self.current_k=None
        omega.requires_grad_(False).eval();sam.requires_grad_(False).eval()
        # Remove ONLY MetricOmega's known-K hook, replacing its hardcoded two-
        # view validation with explicit current-frame conditioning.
        hooks=omega.aggregator.patch_embed._forward_hooks
        for key,value in list(hooks.items()):
            if getattr(value,'__name__','')=='_known_K_hook':del hooks[key]
        self.handle=omega.aggregator.patch_embed.register_forward_hook(self._known_k)
    def _known_k(self,module,args,output):
        if self.current_k is None:raise RuntimeError('Missing current single-frame K')
        value=output['x_norm_patchtokens'] if isinstance(output,dict) else output
        bias=self.omega.intrinsic_embed(self.current_k/256.).to(value.dtype)[:,None]
        return dict(output,x_norm_patchtokens=value+bias) if isinstance(output,dict) else value+bias
    def train(self,mode=True):
        super().train(mode);self.omega.eval();self.sam.eval();return self
    def forward(self,image,k):
        if image.shape!=(1,3,256,256) or k.shape!=(1,4):raise ValueError('Original processed256 single-frame RGB/K required')
        if self.current_k is not None:raise RuntimeError('Nonreentrant visual encoder')
        self.calls+=1;self.current_k=k.detach()
        try:
            with torch.no_grad():
                rgb=F.interpolate(image,size=(512,512),mode='bilinear',align_corners=False,antialias=True)[:,None]
                with torch.autocast(image.device.type,dtype=torch.bfloat16,enabled=image.is_cuda):
                    layers,start=self.omega.aggregator(rgb)
                values=[None if x is None else x.float() for x in layers]
                with torch.autocast(image.device.type,enabled=False):
                    depth,confidence=self.omega.depth_head(values,images=rgb.float(),patch_token_start=start)
                depth=F.interpolate(depth[:,0].permute(0,3,1,2),size=(256,256),mode='bilinear',align_corners=False)*.15
                taps=[values[i][:,:,start:] for i in self.omega.indices]
                proposals=sam_fp32(self.sam,image[:,None])[0][0]
                masks=[torch.as_tensor(x['mask'],device=image.device,dtype=torch.bool) for x in proposals]
            semantic=self.semantic(taps,image[:,None])[:,0]
            confidence=F.interpolate(confidence.reshape(1,1,512,512),size=(256,256),mode='bilinear',align_corners=False)
            return dict(features=taps[-1][:,0],depth=depth,semantic_features=semantic,masks=masks,
                        confidence=confidence,taps=taps,mask_scores=[float(p.get('score',1.)) for p in proposals])
        finally:self.current_k=None
