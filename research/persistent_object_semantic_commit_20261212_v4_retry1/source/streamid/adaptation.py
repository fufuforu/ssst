"""Causal RGB-only StreamVGGT adaptation using an auxiliary pixel-aligned GS head."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.attention import sdpa_kernel,SDPBackend
from .backbone import FrozenStreamVGGT
from .anchors import unproject
from .cameras import render_camera_gauge

class TrainableStreamVGGT(FrozenStreamVGGT):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,use_amp=True,**kwargs)
        self.requires_grad_(True);self.point_head.requires_grad_(False)
        blocks=list(self.aggregator.frame_blocks)+list(self.aggregator.global_blocks)+list(self.camera_head.trunk)
        blocks+=list(getattr(self.aggregator.patch_embed,'blocks',[]))
        for block in blocks:
            original=block.forward
            def wrapped(*args,_fn=original,**kwargs):
                # The outer forward SDPA context has exited during backward.
                # Re-enter MATH inside the checkpointed callable so forward and
                # recomputation save the same attention intermediates.
                def same_backend(*inner_args,**inner_kwargs):
                    with sdpa_kernel(SDPBackend.MATH):
                        return _fn(*inner_args,**inner_kwargs)
                if self.training and torch.is_grad_enabled():return checkpoint(same_backend,*args,use_reentrant=False,**kwargs)
                return same_backend(*args,**kwargs)
            block.forward=wrapped

    def train(self,mode=True):
        nn.Module.train(self,mode);return self

    def forward(self,images,streaming=False):
        with sdpa_kernel(SDPBackend.MATH):return self._forward(images,streaming)

class PixelAdaptation(nn.Module):
    def __init__(self,backbone,renderer):
        super().__init__();self.backbone=backbone;self.renderer=renderer
        self.auxiliary=nn.Sequential(nn.Conv2d(2048,256,1),nn.GELU(),nn.Conv2d(256,20,1))
        nn.init.zeros_(self.auxiliary[-1].weight);nn.init.zeros_(self.auxiliary[-1].bias)

    def generate(self,images):
        assert images.shape==(1,2,3,256,256)
        g=self.backbone(images);gh,gw=g['grid']
        feature=g['features'][-1].permute(0,1,3,2).reshape(2,2048,gh,gw)
        raw=F.interpolate(self.auxiliary(feature),size=(256,256),mode='bilinear',align_corners=False).permute(0,2,3,1).reshape(1,-1,20).float()
        with torch.autocast(images.device.type,enabled=False):
            depth=F.interpolate(g['depth'].permute(0,1,4,2,3).flatten(0,1),size=(256,256),mode='bilinear',align_corners=False).reshape(1,2,1,256,256)
            k=g['intrinsics'].clone();k[...,:2,:]*=256/self.backbone.size
            point=unproject(depth,k,g['c2w']).reshape(1,-1,3)
            focal=((k[...,0,0]+k[...,1,1])*.5)[:,:,None,None].expand(1,2,256,256).reshape(1,-1,1)
            scale=(2*F.softplus(raw[...,:3])*depth.permute(0,1,3,4,2).reshape(1,-1,1)/focal).clamp_min(1e-7)
            rotation=F.normalize(raw[...,3:7]+raw.new_tensor([1.,0.,0.,0.]),dim=-1)
            alpha=(raw[...,7:8]-2).sigmoid()
            dc=(images.permute(0,1,3,4,2).reshape(1,-1,3)-.5)/.28209479177387814+.1*raw[...,8:11].tanh()
            gs=torch.cat((point,alpha,scale,rotation,dc,.1*raw[...,11:20].tanh()),-1)
        return gs,g,k

    def forward(self,batch,perceptual):
        # No GT K/pose/depth or target RGB enters generate().
        images=batch['inputs']['images'][None];truth=batch['supervision'];gs,g,k=self.generate(images)
        novel,gauge=render_camera_gauge(g['c2w'][0],truth['c2w'][:2],truth['c2w'][2:])
        nk=k.new_zeros((2,3,3));v=truth['intrinsics'][2:]
        nk[:,0,0]=v[:,0];nk[:,1,1]=v[:,1];nk[:,0,2]=v[:,2];nk[:,1,2]=v[:,3];nk[:,2,2]=1
        cameras=torch.cat((g['c2w'],novel[None]),1);intr=torch.cat((k,nk[None]),1)
        vec=torch.stack((intr[...,0,0],intr[...,1,1],intr[...,0,2],intr[...,1,2]),-1)
        with torch.autocast(images.device.type,enabled=False):
            render=self.renderer.native.render(gs.float(),torch.linalg.inv(cameras).transpose(-1,-2).float(),gs.new_zeros(3),vec.float())
            rgb=render['images_pred'].clamp(0,1);target=truth['rgb'][None]
            mse=(rgb-target).square().mean();lp=perceptual(rgb.flatten(0,1)*2-1,target.flatten(0,1)*2-1).mean()
            per=-10*(rgb-target).square().flatten(2).mean(-1).clamp_min(1e-12).log10()
            loss=mse+.05*lp
        return loss,dict(loss=float(loss.detach()),mse=float(mse.detach()),lpips=float(lp.detach()),context_psnr=float(per[:,:2].mean().detach()),novel_psnr=float(per[:,2:].mean().detach()),camera_scale=float(gauge['scale']),median_depth=float(g['depth'].detach().median())),g
