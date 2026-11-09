"""Fixed units and tensor-layout conversion only; no pose, SH, or model fitting."""
import torch
GAIN=10.0/.15
NEAR=.015
FAR=15.
def covariance(g):
    # gsplat uses normalized wxyz quaternions. Preserve that exact convention.
    q=torch.nn.functional.normalize(g[...,7:11],dim=-1)
    w,x,y,z=q.unbind(-1)
    R=torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)
    return (R*g[...,None,4:7].square())@R.transpose(-1,-2)
def convert(g,cam_view,intrinsics):
    assert g.ndim==2 and g.shape[-1]==23
    assert torch.isfinite(g).all() and torch.isfinite(cam_view).all() and torch.isfinite(intrinsics).all()
    assert (g[:,4:7]>0).all() and (g[:,7:11].norm(dim=-1)>0).all()
    w2c=cam_view.transpose(-1,-2);c2w=w2c.inverse()
    z=(g[:,:3]@w2c[:3,:3].T+w2c[:3,3])[:,2]
    valid=(z>NEAR)&(z<FAR)
    c2w=c2w.clone();c2w[:3,3]*=GAIN
    fx,fy,cx,cy=intrinsics.unbind();K=torch.eye(3,device=g.device,dtype=g.dtype)
    K[0,0]=fx/256.;K[1,1]=fy/256.;K[0,2]=cx/256.;K[1,2]=cy/256.
    selected=g[valid]
    return dict(extrinsics=c2w[None],intrinsics=K[None],near=g.new_tensor([NEAR*GAIN]),far=g.new_tensor([FAR*GAIN]),image_shape=(256,256),background_color=g.new_zeros(1,3),gaussian_means=selected[None,:,:3]*GAIN,gaussian_covariances=covariance(selected)[None]*GAIN**2,gaussian_sh_coefficients=selected[:,11:].reshape(1,-1,4,3).transpose(-1,-2).contiguous(),gaussian_opacities=selected[None,:,3],use_sh=True),valid

def render(g,cam_view,intrinsics):
    from src.models.cuda_splatting import render_cuda
    inputs,valid=convert(g,cam_view,intrinsics)
    assert valid.any(), 'No Gaussians in fixed original physical frustum'
    with torch.no_grad():rgb,depth=render_cuda(**inputs)
    rgb=rgb[0].clamp(0,1);depth=depth[0]/GAIN
    assert torch.isfinite(rgb).all() and torch.isfinite(depth).all() and (depth>0).any()
    return rgb,depth,dict(total=len(g),inside_original_frustum=int(valid.sum()),unit_gain=GAIN)
