"""Standalone GPU gate, run before the real eight-rank training preflight.

Run via runtime.py on an allocated CUDA node with all caches under this root.
Tests the actual CUDA rasterizer, not the analytic CPU scene fixture.
"""
from pathlib import Path
import json,os,sys
import torch
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'source'))
from streamid.rendering import Renderer
from streamid.runtime import prepare_renderer
torch.manual_seed(73)
if not torch.cuda.is_available():raise RuntimeError('A compatible CUDA compute node is required')
torch.cuda.set_device(0);device='cuda';size=32
prepare_renderer()
renderer=Renderer(size)
gs=torch.zeros(1,12,23,device=device)
gs[0,:,:2]=torch.rand(12,2,device=device)*.8-.4
gs[0,:,2]=torch.linspace(1.7,2.3,12,device=device)
gs[0,:,3]=.7;gs[0,:,4:7]=.09;gs[0,:,7]=1
gs[0,:,11:]=torch.rand(12,12,device=device)*.5
gs.requires_grad_();features=torch.rand(1,12,4,device=device,requires_grad=True)
camera=torch.eye(4,device=device)[None,None].requires_grad_()
k=torch.tensor([[[[30.,0,16.],[0,31.,16.],[0,0,1.]]]],device=device,requires_grad=True)
old=renderer(gs,features,camera,k,detach_geometry_for_masks=True)
new=renderer(gs,features,camera,k,detach_geometry_for_masks=True,differentiate_intrinsics=True)
for name in ['rgb','depth','alpha','masks']:
    torch.testing.assert_close(old[name],new[name],rtol=0,atol=0)
weights=torch.linspace(.1,1.,size*size,device=device).reshape(1,1,1,size,size)
objective=lambda out:(out['rgb']*weights).mean()
loss=objective(new)
gpose,gk,ggs=torch.autograd.grad(loss,(camera,k,gs),retain_graph=True)
ogpose,oggs=torch.autograd.grad(objective(old),(camera,gs),retain_graph=True)
torch.testing.assert_close(gpose,ogpose,rtol=1e-5,atol=1e-7)
torch.testing.assert_close(ggs,oggs,rtol=1e-5,atol=1e-7)
assert torch.isfinite(gk).all() and gpose.norm()>0
# Check the continuous projection separately from rasterization's alpha cutoff
# and discrete tile/support decisions. Diagnosis 89555 found the old .01 pixel
# perturbation crossed a discontinuity; one common .001 step works for all K.
from gsplat.cuda._wrapper import fully_fused_projection
from streamid.camera_rgb_renderer import intrinsic_projection_reference
def project(K):
    return fully_fused_projection(gs[0,:,:3].detach(),None,gs[0,:,7:11].detach(),gs[0,:,4:7].detach(),torch.linalg.inv(camera[0].detach()),K,size,size,eps2d=.3,packed=False,near_plane=.01,far_plane=100.,radius_clip=0.,sparse_grad=False,calc_compensations=False,camera_model='pinhole',opacities=gs[0,:,3].detach())
baseK=k[0].detach().clone().requires_grad_()
radii,xy,_,conic,_=project(baseK.detach())
rx,rc=intrinsic_projection_reference(gs[0,:,:3],gs[0,:,7:11],gs[0,:,4:7],torch.linalg.inv(camera[0]),baseK,radii,size,size)
valid=(radii>0).all(-1)
torch.testing.assert_close(xy[valid],rx[valid],rtol=1e-5,atol=2e-6)
torch.testing.assert_close(conic[valid],rc[valid],rtol=1e-5,atol=2e-6)
wx=torch.linspace(.2,1.,xy.numel(),device=device).reshape_as(xy)
wc=torch.linspace(.3,.7,conic.numel(),device=device).reshape_as(conic)
projection_objective=lambda x,c:((x*wx).sum(-1)+(c*wc).sum(-1))[valid].sum()
projection_grad=torch.autograd.grad(projection_objective(rx,rc),baseK)[0]
projection_differences={}
for row,col in [(0,0),(1,1),(0,2),(1,2)]:
    samples=[]
    for eps in [.1,.03]:
        kp=baseK.detach().clone();km=baseK.detach().clone();kp[...,row,col]+=eps;km[...,row,col]-=eps
        with torch.no_grad():
            _,xp,_,cp,_=project(kp);_,xm,_,cm,_=project(km)
            numeric=(projection_objective(xp,cp)-projection_objective(xm,cm))/(2*eps)
        analytic=projection_grad[...,row,col].sum()
        torch.testing.assert_close(analytic,numeric,rtol=.01,atol=2e-5)
        samples.append(dict(eps=eps,analytic=float(analytic),finite_difference=float(numeric)))
    projection_differences[str((row,col))]=samples
differences={}
for row,col in [(0,0),(1,1),(0,2),(1,2)]:
    eps=.001;kp=k.detach().clone();km=k.detach().clone();kp[...,row,col]+=eps;km[...,row,col]-=eps
    with torch.no_grad():
        plus=objective(renderer(gs.detach(),features.detach(),camera.detach(),kp))
        minus=objective(renderer(gs.detach(),features.detach(),camera.detach(),km))
    numeric=(plus-minus)/(2*eps);analytic=gk[...,row,col].sum()
    torch.testing.assert_close(analytic,numeric,rtol=.05,atol=2e-6)
    differences[str((row,col))]=dict(analytic=float(analytic),finite_difference=float(numeric))
assert gk[...,0,0].abs().sum()>0 and gk[...,1,1].abs().sum()>0
mask_grads=torch.autograd.grad(new['masks'].sum(),(gs,camera,k,features),allow_unused=True)
assert all(g is None or g.abs().sum()==0 for g in mask_grads[:3])
assert mask_grads[3] is not None and mask_grads[3].abs().sum()>0
report=dict(passed=True,GPU=torch.cuda.get_device_name(),native_forward_bitwise_equal=True,existing_pose_and_GS_gradients_preserved=True,intrinsic_finite_difference=differences,pixel_difference_step=.001,pixel_rtol=.05,pixel_atol=2e-6,projection_intrinsics_finite_difference_verified=True,projection_finite_difference=projection_differences,mask_geometry_isolated=True)
(R/('RENDERER_'+os.environ['JOINT_ARM']+'.json')).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
