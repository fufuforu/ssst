"""Native gsplat RGB+ED forward with its missing intrinsic derivative filled in.

Only the Novel RGB path opts in. Keep CUDA projection values, visibility/tile
selection, splatting, and GS/view gradients. Add the K derivative of gsplat's
own PyTorch pinhole projection (mean AND covariance/conic). No pixel warp,
finite-difference gradient, new loss, or change to the installed gsplat package.
"""
import math
import torch


def intrinsic_projection_reference(means,quats,scales,viewmats,Ks,radii,width,height):
    """K-only reference graph, excluding invisible/invalid depth singularities."""
    from gsplat.cuda._torch_impl import _quat_scale_to_covar_preci,_fully_fused_projection
    with torch.no_grad():
        covars,_=_quat_scale_to_covar_preci(quats.detach(),scales.detach(),True,False,triu=False)
    projected=[];conics=[]
    for j in range(len(viewmats)):
        ids=(radii[j]>0).all(-1).nonzero().flatten()
        mean=Ks.new_zeros((len(means),2));conic=Ks.new_zeros((len(means),3))
        if len(ids):
            _,p,_,c,_=_fully_fused_projection(means.detach()[ids],covars[ids],viewmats.detach()[j:j+1],Ks[j:j+1],width,height,eps2d=.3)
            mean=mean.index_copy(0,ids,p[0]);conic=conic.index_copy(0,ids,c[0])
        else:
            # A completely empty image has zero intrinsic sensitivity.
            mean=mean+Ks[j].sum()*0;conic=conic+Ks[j].sum()*0
        projected.append(mean);conics.append(conic)
    return torch.stack(projected),torch.stack(conics)


def add_intrinsic_derivative(native,reference):
    # Exact native forward; only reference's K derivative is added.
    return native+(reference-reference.detach())


def rasterize_camera_rgb(means,quats,scales,opacity,colors,viewmats,Ks,width,height,near,far,backgrounds):
    """Restricted to the existing renderer's unpacked, classic RGB+ED mode."""
    from gsplat.cuda._wrapper import fully_fused_projection,isect_tiles,isect_offset_encode,rasterize_to_pixels
    radii,xy,depth,conic,_=fully_fused_projection(
        means,None,quats,scales,viewmats,Ks.detach(),width,height,eps2d=.3,
        packed=False,near_plane=near,far_plane=far,radius_clip=0.,sparse_grad=False,
        calc_compensations=False,camera_model='pinhole',opacities=opacity)
    if torch.is_grad_enabled() and Ks.requires_grad:
        ref_xy,ref_conic=intrinsic_projection_reference(means,quats,scales,viewmats,Ks,radii,width,height)
        xy=add_intrinsic_derivative(xy,ref_xy);conic=add_intrinsic_derivative(conic,ref_conic)
    count=len(viewmats);tile=16;tw=math.ceil(width/tile);th=math.ceil(height/tile)
    _,isects,flat=isect_tiles(xy,radii,depth,tile,tw,th,packed=False,n_images=count)
    offsets=isect_offset_encode(isects,count,tw,th).reshape(count,th,tw)
    rgba=torch.cat((colors[None].expand(count,-1,-1),depth[...,None]),-1)
    bg=torch.cat((backgrounds,backgrounds.new_zeros((count,1))),-1)
    pixels,alpha=rasterize_to_pixels(xy,conic,rgba,opacity[None].expand(count,-1),width,height,tile,offsets,flat,backgrounds=bg,packed=False)
    pixels=torch.cat((pixels[...,:3],pixels[...,3:]/alpha.clamp_min(1e-10)),-1)
    return pixels,alpha


def camera_gradient_renderer(base):
    """Keep SH1/view-color evaluation and override only RGB rasterization."""
    from .vendor.local_renderer.sh1 import SH1Renderer
    class CameraGradientSH1Renderer(SH1Renderer):
        def render_standard(self,means3D,opacity,scales,rotations,rgbs,viewmat,Ks,backgrounds,H,W,near_plane,far_plane):
            pixels=[];alphas=[]
            for b in range(len(means3D)):
                image,alpha=rasterize_camera_rgb(means3D[b],rotations[b],scales[b],opacity[b],rgbs[b],viewmat[b],Ks[b],W,H,near_plane,far_plane,backgrounds[b])
                pixels.append(image);alphas.append(alpha)
            pixels=torch.stack(pixels).permute(0,1,4,2,3)
            return dict(images_pred=pixels[:,:,:3],depths_pred=pixels[:,:,3:],alphas_pred=torch.stack(alphas).permute(0,1,4,2,3))
    return CameraGradientSH1Renderer(base.opt)
