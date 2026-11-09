"""InstTok3D-inspired RGB+K preadaptation; no GT poses/depth in this generation API."""
from pathlib import Path
from contextlib import contextmanager
import hashlib,json,sys
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from tokengs.models.dual_stream_initialization import unproject
from scripts.unposed_gt_protocol import validate_K,UNITS_PER_METER
ROOT=Path(__file__).resolve().parents[2]
OMEGA_SOURCE=ROOT/'third_party/native_querysplat/third_party/vggt_omega'
sys.path.insert(0,str(OMEGA_SOURCE))
OFFICIAL_SHA='c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934'

def enable_checkpointing(model):
    """Preserve state-dict names, checkpoint nested tensor/list/rope arguments."""
    blocks=list(model.aggregator.patch_embed.blocks)+list(model.aggregator.frame_blocks)+list(model.aggregator.inter_frame_blocks)+list(model.camera_head.trunk)
    for block in blocks:
        original=block.forward
        def wrapped(*args,_fn=original,**kwargs):
            if model.training and torch.is_grad_enabled():return checkpoint(_fn,*args,use_reentrant=False,**kwargs)
            return _fn(*args,**kwargs)
        block.forward=wrapped


def normalized_K(intrinsics):
    validate_K(intrinsics)
    return intrinsics.float()/256.


def pixel_gaussians(geometry,raw,rgb):
    """One SH1 Gaussian at each predicted Context point; no free XYZ bypass."""
    b,v,_,h,w=rgb.shape;assert b==1 and v==2 and raw.shape==(b,v,20,h,w)
    flat=raw.permute(0,1,3,4,2).reshape(b,-1,20)
    points=geometry['points'].reshape(b,-1,3)
    depth=geometry['depth'].permute(0,1,3,4,2).reshape(b,-1,1)
    focal=(geometry['k'][...,0,0]+geometry['k'][...,1,1])*.5
    focal=focal[:,:,None,None].expand(b,v,h,w).reshape(b,-1,1)
    scales=(2*F.softplus(flat[...,:3])*depth/focal).clamp_min(1e-7)
    identity=flat.new_tensor([1.,0.,0.,0.]);rotation=F.normalize(flat[...,3:7]+identity,dim=-1)
    alpha=torch.sigmoid(flat[...,7:8]-2.)
    color=rgb.permute(0,1,3,4,2).reshape(b,-1,3)
    dc=(color-.5)/.28209479177387814+.1*flat[...,8:11].tanh()
    rest=.1*flat[...,11:20].tanh()
    return torch.cat((points,alpha,scales,rotation,dc,rest),-1)


class MetricOmega(nn.Module):
    def __init__(self,checkpoint_path):
        super().__init__()
        from vggt_omega.models.aggregator import Aggregator
        from vggt_omega.models.heads.camera_head import CameraHead
        from vggt_omega.models.heads.dense_head import DenseHead
        self.indices=(4,11,17,23)
        self.aggregator=Aggregator(patch_size=16,embed_dim=1024,depth=24,num_heads=16,mlp_ratio=4.,cached_layer_indices=self.indices)
        self.camera_head=CameraHead(dim_in=2048)
        self.depth_head=DenseHead(dim_in=2048,patch_size=16,intermediate_layer_idx=list(self.indices))
        original=torch.load(checkpoint_path,map_location='cpu',weights_only=True,mmap=True)
        for module,prefix in [(self.aggregator,'aggregator.'),(self.camera_head,'camera_head.'),(self.depth_head,'dense_head.')]:
            module.load_state_dict({k[len(prefix):]:v for k,v in original.items() if k.startswith(prefix)},strict=True)
        del original
        self.intrinsic_embed=nn.Linear(4,1024);nn.init.zeros_(self.intrinsic_embed.weight);nn.init.zeros_(self.intrinsic_embed.bias)
        self.context_K=None;self.retain_native_tokens=True
        self.aggregator.patch_embed.register_forward_hook(self._known_K_hook)
        for p in self.depth_head.proj_conf.parameters():p.requires_grad_(False)
        self.source_identity=dict(official_sha256=OFFICIAL_SHA,geometry='first_Context_metric_no_median_normalization',K_conditioning='normalized_K_Linear4to1024_added_to_DINO_patch_output')

    def _known_K_hook(self,module,args,output):
        if self.context_K is None:raise RuntimeError('Metric Omega needs known Context K; no GT pose/depth argument')
        k=normalized_K(self.context_K).reshape(-1,4)
        feature=output['x_norm_patchtokens'] if isinstance(output,dict) else output
        bias=self.intrinsic_embed(k).to(feature.dtype)[:,None,:]
        return dict(output,x_norm_patchtokens=feature+bias) if isinstance(output,dict) else feature+bias

    def forward(self,rgb,context_K=None):
        from vggt_omega.utils.pose_enc import encoding_to_camera
        previous=self.context_K
        if context_K is not None:self.context_K=context_K
        try:
            validate_K(self.context_K);b,v,_,h,w=rgb.shape
            if b!=1 or v not in (2,4) or (h,w)!=(256,256) or self.context_K.shape[1]!=v:raise ValueError('Only Context RGB at original256; no Target images')
            images=F.interpolate(rgb.flatten(0,1),size=(512,512),mode='bilinear',align_corners=False,antialias=True).reshape(b,v,3,512,512)
            with torch.autocast(rgb.device.type,dtype=torch.bfloat16,enabled=rgb.is_cuda):layers,start=self.aggregator(images)
            with torch.autocast(rgb.device.type,enabled=False):
                values=[None if x is None else x.float() for x in layers]
                pose=self.camera_head([values[23]],patch_token_start=start)
                extrinsic,_=encoding_to_camera(pose.float(),(512,512),build_intrinsics=False)
                depth,conf=self.depth_head(values,images=images.float(),patch_token_start=start)
                c2w=torch.linalg.inv(torch.cat((extrinsic,extrinsic.new_tensor([0.,0.,0.,1.])[None,None,None].expand(b,v,1,4)),-2))
                c2w=torch.linalg.inv(c2w[:,:1])@c2w
                c2w=torch.cat((torch.cat((c2w[...,:3,:3],c2w[...,:3,3:4]*UNITS_PER_METER),-1),c2w[...,3:4,:]),-2)
                depth=F.interpolate(depth.permute(0,1,4,2,3).flatten(0,1),size=(h,w),mode='bilinear',align_corners=False).reshape(b,v,1,h,w)*UNITS_PER_METER
                conf=F.interpolate(conf.reshape(b*v,1,512,512),size=(h,w),mode='bilinear',align_corners=False).reshape(b,v,1,h,w)
                q=self.context_K;k=q.new_zeros((b,v,3,3));k[...,0,0]=q[...,0];k[...,1,1]=q[...,1];k[...,0,2]=q[...,2];k[...,1,2]=q[...,3];k[...,2,2]=1
                points=unproject(depth,k,c2w)
            if not all(torch.isfinite(t).all() for t in [depth,c2w,points,conf,k]) or not (depth>0).all():raise FloatingPointError('Invalid metric predictions; no median/fitted-scale fallback')
            return dict(patch_layers=[values[i][:,:,start:] for i in self.indices],native_layers={i:values[i] for i in self.indices},native_patch_start=start,c2w=c2w,k=k,depth=depth,confidence=conf,points=points,median_depth=depth.flatten(1).median(1).values,metric_units_per_meter=UNITS_PER_METER)
        finally:self.context_K=previous


class PixelAlignedAdaptation(nn.Module):
    def __init__(self,omega,opt):
        super().__init__();self.omega=omega
        self.auxiliary=nn.Sequential(nn.Conv2d(2048,256,1),nn.GELU(),nn.Conv2d(256,20,1))
        nn.init.zeros_(self.auxiliary[-1].weight);nn.init.zeros_(self.auxiliary[-1].bias)
        from tokengs.rendering.sh1 import SH1Renderer
        self.renderer=SH1Renderer(opt.evolve(znear=.015,zfar=15.))
    def generate(self,context_rgb,context_K):
        geometry=self.omega(context_rgb,context_K)
        f=geometry['patch_layers'][-1];b,v,n,c=f.shape;side=int(n**.5);assert side*side==n
        raw=self.auxiliary(f.permute(0,1,3,2).reshape(b*v,c,side,side))
        raw=F.interpolate(raw,size=(256,256),mode='bilinear',align_corners=False).reshape(b,v,20,256,256)
        return pixel_gaussians(geometry,raw,context_rgb),geometry
    def forward(self,batch,perceptual):
        # ONLY the two declared tensors enter generation; GT data enters rendering/loss below.
        g,geo=self.generate(batch['images_input'],batch['intrinsics_all'][:,:2])
        render=self.renderer.render(g,batch['cam_view_all'],g.new_zeros(3),batch['intrinsics_all'])
        image=render['images_pred'].clamp(0,1);truth=batch['images_all'];mse=(image-truth).square().mean()
        lp=perceptual(image.flatten(0,1)*2-1,truth.flatten(0,1)*2-1).mean()
        perview=(image-truth).square().flatten(2).mean(-1);psnr=-10*perview.clamp_min(1e-12).log10()
        return mse+.05*lp,dict(mse=mse,lpips=lp,psnr=psnr.mean(),psnr_context=psnr[:,:2].mean(),psnr_novel=psnr[:,2:].mean(),median_depth_m=geo['median_depth'].mean()/.15),geo


class FrozenMetricOmega(MetricOmega):
    def __init__(self,cfg):
        super().__init__(cfg['options']['vggt_checkpoint'])
        receipt=json.loads(Path(cfg['adaptation_receipt']).read_text())
        if receipt['status']!='PASSED' or receipt['updates']!=3129 or receipt['code_sha']!=cfg.get('adaptation_code_sha',cfg['code_sha']):raise ValueError('Adaptation has no valid completion receipt')
        from scripts.verified_runtime_stage import sha
        path=Path(receipt['checkpoint']);assert sha(path)==receipt['checkpoint_sha256']
        state=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
        assert state['meta']['code_sha']==cfg.get('adaptation_code_sha',cfg['code_sha']) and state['meta']['official_omega_sha256']==OFFICIAL_SHA
        self.load_state_dict(state['omega'],strict=True)
        self.source_identity.update(adapted_checkpoint=str(path),adapted_sha256=receipt['checkpoint_sha256'],adaptation_updates=3129,adaptation_code_sha=receipt['code_sha'])
        self.requires_grad_(False);self.eval()
    def train(self,mode=True):return super().train(False)
    @torch.no_grad()
    def forward(self,rgb):return super().forward(rgb)


def initialize_adapted_zero(model,saved,cfg):
    """Copy identical ZERO understanding weights; intentionally replace the frozen Omega asset."""
    from scripts.native_joint4_support import task_state
    assert saved['progress']==dict(epoch=0,update_in_epoch=0,full_updates=0) and not saved['optimizer']['state']
    expected=dict(saved['meta']['config'])
    overrides=cfg.get('initialization_config_overrides',{})
    if overrides:
        assert overrides=={'max_superpoints':999} and expected['max_superpoints']==512
        expected.update(overrides)
    assert expected==model.config.to_dict()
    assert saved['meta']['manifest_sha256']==cfg['manifest_sha256'] and saved['meta']['heldout_sha256']==cfg['heldout_sha256']
    assert saved['meta']['omega_identity']['sha256']==model.frozen_omega.source_identity['official_sha256']==OFFICIAL_SHA
    assert model.sam_proposals.source_identity==saved['meta']['sam_identity']
    prefixes=('gfm_projection.','core.initializer.understanding.','core.semantic_memory.','core.panoptic.')
    target=task_state(model);copied=[]
    with torch.no_grad():
        for n,p in target.items():
            if n.startswith(prefixes):
                assert n in saved['model'] and p.shape==saved['model'][n].shape;p.copy_(saved['model'][n]);assert torch.equal(p.cpu(),saved['model'][n]);copied.append(n)
    assert set(copied)=={n for n in saved['model'] if n.startswith(prefixes) and '.anchor_attention.' not in n}
    return dict(status='PASSED',source_updates=0,empty_adam=True,copied_understanding_tensors=copied,native_reconstruction='fresh original seed42; no task checkpoint loaded',adapted_frozen_omega=model.frozen_omega.source_identity,initialization_config_overrides=overrides)
