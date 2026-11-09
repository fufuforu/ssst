"""Official SIU3R FoV RGB/depth; full-K feature rasterization stays unchanged."""
from pathlib import Path
import sys
import torch
from tokengs.rendering.gs import GaussianRenderer
NATIVE=Path(__file__).resolve().parents[2]/'third_party/official_siu3r_native'
sys.path.insert(0,str(NATIVE))
from tokengs.rendering.official_siu3r_cuda import render_cuda
GAIN=10./.15

def covariance(g):
    q=torch.nn.functional.normalize(g[...,7:11],dim=-1)
    w,x,y,z=q.unbind(-1)
    R=torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)
    return (R*g[...,None,4:7].square())@R.transpose(-1,-2)

def convert(g,cam_view,intrinsics,near=.015,far=15.,gain=GAIN):
    assert g.ndim==2 and g.shape[-1] in (23,86)
    w2c=cam_view.transpose(-1,-2);c2w=w2c.inverse()
    z=(g[:,:3]@w2c[:3,:3].T+w2c[:3,3])[:,2]
    valid=(z>near)&(z<far)
    c2w=torch.cat((torch.cat((c2w[:3,:3],c2w[:3,3:4]*gain),-1),c2w[3:]),0)
    fx,fy,cx,cy=intrinsics.unbind();zero=fx*0.;one=zero+1
    K=torch.stack((fx/256,zero,cx/256,zero,fy/256,cy/256,zero,zero,one)).reshape(3,3)
    selected=g[valid];n=(g.shape[-1]-11)//3
    assert len(selected)>0,'No GS centers inside fixed physical frustum'
    return dict(extrinsics=c2w[None],intrinsics=K[None],near=g.new_tensor([near*gain]),far=g.new_tensor([far*gain]),image_shape=(256,256),background_color=g.new_zeros(1,3),gaussian_means=selected[None,:,:3]*gain,gaussian_covariances=covariance(selected)[None]*gain**2,gaussian_sh_coefficients=selected[:,11:].reshape(1,-1,n,3).transpose(-1,-2).contiguous(),gaussian_opacities=selected[None,:,3],use_sh=True)

class OfficialFoVRenderer(GaussianRenderer):
    def __init__(self,opt,*,gain=GAIN):super().__init__(opt);self.gain=gain
    def render(self,gaussians,cam_view,bg_color=None,intrinsics=None):
        assert gaussians.shape[0]==1 and gaussians.shape[-1] in (23,86)
        assert tuple(self.opt.img_size)==(256,256)
        assert bg_color is not None and bg_color.eq(0).all()
        images=[];depths=[]
        with torch.autocast(gaussians.device.type,enabled=False):
            g=gaussians[0].float()
            for v in range(cam_view.shape[1]):
                kwargs=convert(g,cam_view[0,v].float(),intrinsics[0,v].float(),self.opt.znear,self.opt.zfar,self.gain)
                rgb,depth=render_cuda(**kwargs)
                images.append(rgb);depths.append(depth[:,None]/self.gain)
        return dict(images_pred=torch.stack(images,1),depths_pred=torch.stack(depths,1))
