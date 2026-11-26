# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn
from .layers import project_points


def understanding_maps(mass,alpha,pred):
    regions=(mass/alpha.clamp_min(1e-6)).clamp(0,1)
    q=pred['p_class'].shape[1]
    semantic=regions.new_zeros((*regions.shape[:2],20,*regions.shape[-2:]))
    semantic[:,:,:2]=regions[:,:,q:q+2]
    semantic[:,:,2:]=torch.einsum('bvqhw,bqc->bvchw',regions[:,:,:q],pred['p_class'][...,:18])
    semantic=semantic/semantic.sum(2,keepdim=True).clamp_min(1e-6)
    score=regions[:,:,:q]*(1-pred['p_class'][...,-1])[:,None,:,None,None]
    score=score*pred['active_mask'][:,None,:,None,None]
    if q:
        best,slot=score.max(2)
        instance=torch.gather(pred['object_ids'][:,None].expand(-1,slot.shape[1],-1),2,
            slot.flatten(2)).reshape_as(slot)+1
        instance=torch.where(best>.25,instance,torch.zeros_like(instance))
    else:instance=torch.zeros_like(semantic[:,:,0],dtype=torch.long)
    label=semantic.argmax(2)
    # Stuff never carries an instance ID. Packed value uses internal zero-based
    # class+1 *1000 plus persistent instance ID, matching data export convention.
    instance=torch.where(label>=2,instance,torch.zeros_like(instance))
    return dict(region_mass=regions,semantic_scores=semantic,semantic=label,
        instance=instance,panoptic=(label+1)*1000+instance,alpha=alpha)


class A2Renderer(nn.Module):
    def __init__(self,native):super().__init__();self.native=native
    def lift(self,features,gs,c2w,k):
        from tokengs.models.object_locus_panoptic_v1_lift import lift_features
        from tokengs.models.input_types import ModelInputDecoder
        # Existing adjoint detaches geometry and cameras, only semantic features
        # receive gradients, preserving the A2 task-isolation contract.
        decoder=ModelInputDecoder(cam_view=torch.linalg.inv(c2w).transpose(-1,-2)[:,None],intrinsics=k[:,None])
        # Adjoint grad_outputs must match renderer image dimensions. A2 semantic
        # grid is 128x128 while the processed renderer is 256x256.
        features=torch.nn.functional.interpolate(features,size=tuple(self.native.opt.img_size),
            mode='bilinear',align_corners=False)
        with torch.autocast(features.device.type,enabled=False):
            evidence,_,mass=lift_features(features[:,None].float(),gs.float(),decoder,self.native)
        return evidence,mass
    def render_scene(self,pred,c2w,k):
        view=torch.linalg.inv(c2w).transpose(-1,-2)
        rgb=self.native.render(pred['gaussians'],view,pred['gaussians'].new_zeros(3),k)
        feature=self.native.render_feature_channels(pred['gaussians'].detach(),pred['membership'],view,k)
        return dict(rgb,**understanding_maps(feature['images_pred'],feature['alphas_pred'],pred))

    def render_understanding(self,pred,c2w,k):
        view=torch.linalg.inv(c2w).transpose(-1,-2)
        feature=self.native.render_feature_channels(pred['gaussians'].detach(),pred['membership'],view,k)
        return understanding_maps(feature['images_pred'],feature['alphas_pred'],pred)


class ReferenceRenderer(nn.Module):
    """Small CPU/GPU differentiable reference, for engineering tests only.

    Not used for ScanNet training/scoring; it deliberately does not pretend to
    reproduce occlusion/anisotropic covariance of the pinned CUDA rasterizer.
    """
    def __init__(self,size=8):super().__init__();self.size=size
    def weights(self,gs,c2w,k):
        size=self.size
        grid,valid,depth=project_points(gs[...,:3],c2w,k,size,size)
        yy,xx=torch.meshgrid(torch.linspace(-1,1,size,device=gs.device),torch.linspace(-1,1,size,device=gs.device),indexing='ij')
        pixels=torch.stack((xx,yy),-1).reshape(-1,2)
        sigma=(gs[...,4:7].mean(-1)/depth.clamp_min(.05)).clamp(.05,1)
        weight=torch.exp(-.5*((grid[:,:,None]-pixels[None,None])/sigma[:,:,None,None]).square().sum(-1))
        return weight*gs[...,3:4]*valid[:,:,None],depth
    def lift(self,features,gs,c2w,k):
        grid,valid,_=project_points(gs[...,:3],c2w,k,self.size,self.size)
        sampled=torch.nn.functional.grid_sample(features,grid[:,None],align_corners=False)[:,:,0].transpose(1,2)
        mass=valid[:,:,None].float()*gs[...,3:4].detach()
        return sampled*valid[:,:,None],mass
    def render_scene(self,pred,c2w,k):
        views=[]
        gs=pred['gaussians']
        for v in range(c2w.shape[1]):
            weight,depth=self.weights(gs,c2w[:,v],k[:,v]);total=weight.sum(1).clamp_min(1e-6)
            alpha=(1-(-total).exp()).reshape(1,1,self.size,self.size)
            color=(gs[...,11:14]*.28209479177+.5).clamp(0,1)
            rgb=torch.einsum('bnp,bnc->bcp',weight,color)/total[:,None]
            dep=(weight*depth[:,:,None]).sum(1)/total
            # Understanding must not backpropagate into geometry.
            membership=torch.einsum('bnp,bnq->bqp',weight.detach(),pred['membership'])/total.detach()[:,None]
            views.append((rgb.reshape(1,3,self.size,self.size),dep.reshape(1,1,self.size,self.size),
                membership.reshape(1,-1,self.size,self.size)*alpha,alpha))
        rgb,depth,mass,alpha=(torch.stack([v[i] for v in views],1) for i in range(4))
        return dict(images_pred=rgb,depths_pred=depth,**understanding_maps(mass,alpha,pred))
