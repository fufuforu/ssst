"""Bounded, detached diagnostics; no training loss or gradient modification."""
import json,os
from pathlib import Path
import torch


def stats(x):
    x=x.detach().float().reshape(-1)
    if not x.numel():return dict(count=0)
    assert torch.isfinite(x).all()
    q=torch.quantile(x,torch.tensor([.5,.9,.95],device=x.device))
    return dict(count=x.numel(),mean=float(x.mean()),median=float(q[0]),p90=float(q[1]),p95=float(q[2]),max=float(x.max()))


def summarize(s,children=16):
    ix=s['indices']//children
    mixed=(ix!=ix[:,:1]).any(-1)
    out=dict(supported_fraction=float(s['valid'].float().mean()),unsupported_fraction=float((~s['valid']).float().mean()),
        observation_count=len(ix),cross_token_competition_fraction=float(mixed.float().mean()) if len(ix) else 0,
        same_token_only_fraction=float((~mixed).float().mean()) if len(ix) else 0,
        suppressed_fraction=float((s['reliability']<.1).float().mean()) if len(ix) else 0,
        effective_assignment_mass=float(s['effective_weights'].sum()),
        nearest_distance=stats(s['nearest_distance']),assignment_distance=stats(s['assignment_distance']),
        support_mass=stats(s['mass']),observation_assignment_ess=stats(s['ess']),competition=stats(s['competition']),
        anchor_radius=stats(s['radius']),position_residual=stats(s['position_delta'].norm(dim=-1)),
        scale_ratio=stats((s['final'][:,4:7]/s['base'][:,4:7].clamp_min(1e-20)).mean(-1)),
        rotation_angle_radians=stats(2*torch.atan(s['rotation_delta'].norm(dim=-1))),opacity_delta=stats(s['opacity_delta']),
        position_boundary_fraction=float(((s['position_delta'].abs()/s['radius'][:,None].clamp_min(1e-6))>=.25*.99).any(-1).float().mean()),
        scale_boundary_fraction=float((s['scale_log_delta'].abs()>=.99).any(-1).float().mean()),
        rotation_boundary_fraction=float((s['rotation_delta'].abs()>=.99).any(-1).float().mean()),
        knn_seconds=s['knn_seconds'],scatter_seconds=s['scatter_seconds'])
    for key in ['mass','competition']:
        values=s[key].flatten();valid=s['valid'].flatten();bounds=torch.quantile(values[valid],torch.tensor([.33,.67],device=values.device)) if valid.any() else values.new_zeros(2)
        groups={}
        for name,mask in [('unsupported',~valid),('low',valid&(values<=bounds[0])),('mid',valid&(values>bounds[0])&(values<=bounds[1])),('high',valid&(values>bounds[1]))]:
            groups[name]=dict(position=stats(s['position_delta'].norm(dim=-1)[mask]),scale=stats(s['scale_log_delta'][mask]),opacity=stats(s['opacity_delta'][mask]))
        out[key+'_groups']=groups
    return out


def training(model,update_index,limit):
    native=model.core.reconstruction;module=native.rcgg
    root=Path(model._anchor_diagnostic_config['run_root'])/('smoke' if model._anchor_smoke else 'train')
    rank=int(os.environ['RANK'])
    if update_index in (0,1,limit-1):
        grads={n:float(p.grad.float().norm()) if p.grad is not None else None for n,p in module.named_parameters()}
        assert all(v is not None and torch.isfinite(torch.tensor(v)) for v in grads.values()),grads
        assert grads['head.weight']>0
        if update_index>0:assert grads['encoder.0.weight']>0,'Responsibility encoder receives no gradient after zero-head first update'
        assert torch.isfinite(native.non_rgb_activation_head.deconv.weight.grad).all()
        (root/f'RCGG_GRADIENTS_{update_index+1}_rank{rank:02d}.json').write_text(json.dumps(dict(status='PASSED',gradients=grads,first_update_zero_encoder_expected=True),indent=2))
    if update_index in (0,1,limit-1) or update_index%100==0:
        record=dict(update=update_index+1,scenes=[summarize(s) for s in module.last],added_parameters=sum(p.numel() for p in module.parameters()))
        with (root/f'RCGG_DIAGNOSTICS_rank{rank:02d}.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')


def render_identity(model,pred,batch):
    """Smoke-only baseline/zero-head render parity, using the same base prediction."""
    from tokengs.models.qp_anchor_joint4 import scale_gaussians
    module=model.core.reconstruction.rcgg
    assert module.identity_verified
    base=torch.stack([s['base'] for s in module.last])
    assert torch.equal(base,pred['native_gaussians'].detach())
    baseline=dict(pred,gaussians=scale_gaussians(base,.25),native_gaussians=base)
    current=dict(pred,gaussians=pred['gaussians'].detach(),native_gaussians=pred['native_gaussians'].detach())
    with torch.no_grad():
        a=model.render_generated_gt(baseline,batch);b=model.render_generated_gt(current,batch)
    errors={}
    for k in ['images_pred','depths_pred']:
        torch.testing.assert_close(a[k],b[k],rtol=1e-6,atol=1e-7)
        errors[k]=float((a[k]-b[k]).abs().max())
    root=Path(model._anchor_diagnostic_config['run_root'])/'smoke'
    (root/f'RCGG_RENDER_IDENTITY_rank{int(os.environ["RANK"]):02d}.json').write_text(json.dumps(dict(status='PASSED',gaussians_exactly_equal=True,render_max_abs=errors),indent=2))
