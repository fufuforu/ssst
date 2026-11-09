"""GPU gate: physical units, real backward, effective official SH degree."""
import torch
from tokengs.rendering.official_fov import OfficialFoVRenderer,GAIN
from tokengs.models.qp_anchor_joint4 import scale_gaussians,scale_cam_view

def verify(model,device):
    g=torch.zeros(1,40,86,device=device);x=torch.linspace(-.025,.025,40,device=device)
    g[0,:,0]=x;g[0,:,1]=x.flip(0)*.3;g[0,:,2]=.3;g[...,3]=.5;g[...,4:7]=g.new_tensor([.003,.004,.005]);g[...,7]=1;g[...,11:14]=.3
    g[0,0,2]=.0075;g[0,1,2]=16.5
    cam=torch.eye(4,device=device)[None,None].repeat(1,2,1,1);cam[0,1,3,0]=-.0225
    K=torch.tensor([240.,241.,127.5,129.],device=device)[None,None].expand(1,2,4);bg=torch.zeros(3,device=device)
    a=model.metric_gs.render(g,cam,bg,K)
    meter=OfficialFoVRenderer(model.opt.evolve(znear=.1,zfar=100.),gain=10.)
    b=meter.render(scale_gaussians(g,1/.15),scale_cam_view(cam,1/.15),bg,K)
    errors={}
    for key in ['images_pred','depths_pred']:
        target=b[key]*(.15 if key=='depths_pred' else 1.)
        torch.testing.assert_close(a[key],target,rtol=3e-4,atol=5e-5);errors[key]=float((a[key]-target).abs().max())
    # Perturb only unused degree4 coefficients: official current forward is identical.
    changed=g.clone();changed[...,11:].reshape(1,40,25,3)[:,:,16:]=.7
    c=model.metric_gs.render(changed,cam,bg,K)
    torch.testing.assert_close(a['images_pred'],c['images_pred'],rtol=0,atol=0)
    leaf=g.detach().clone().requires_grad_(True);render=model.metric_gs.render(leaf,cam,bg,K)
    ramp=torch.linspace(.2,1.,256,device=device)[None,None,None,None,:]
    loss=(render['images_pred']*ramp).mean();loss.backward();grad=leaf.grad
    assert grad is not None and torch.isfinite(grad).all()
    shgrad=grad[...,11:].reshape(1,40,25,3)
    assert shgrad[:,:,:16].abs().sum()>0 and shgrad[:,:,4:16].abs().sum()>0
    assert shgrad[:,:,16:].eq(0).all()
    assert grad[...,:3].abs().sum()>0 and grad[...,3:7].abs().sum()>0
    return dict(status='PASSED',output_units_per_meter=.15,physical_near_m=.1,physical_far_m=100.,background='black',unit_roundtrip_max_abs=errors,configured_degree=4,effective_degree=3,coefficients=25,unused_degree4_forward_invariant=True,unused_degree4_grad_zero=True,higher_active_SH_gradient_nonzero=True,geometry_gradient_nonzero=True,official_CUDA_forward_backward=True,GT_baseline_fit=False)
