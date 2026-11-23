"""Integrated real-model checks called by the preserved training loop."""
import json,os
from pathlib import Path
import torch


def verify_anchor_output(model,pred,step):
    native=model.core.reconstruction;s=native.anchor_seed;plan=s['plan']
    budget=native.opt.num_gs_tokens;children=native.opt.num_gaussians_per_token
    assert pred['native_gaussians'].shape==(1,budget*children,23)
    assert pred['initial_anchor_mu'].shape==(1,budget,3)
    assert torch.isfinite(pred['native_gaussians']).all()
    owner=s['sp_owner'][0]
    assert owner.shape==(budget,) and len(plan['indices'])==budget
    assert plan['diagnostics']['invalid_anchor_fraction']==0
    if plan['diagnostics']['repeated_anchor_fraction']==0:
        assert plan['indices'].unique().numel()==budget
    root=Path(model._anchor_diagnostic_config['run_root'])/('smoke' if model._anchor_smoke else 'train')
    record=dict(status='PASSED',step=step,token_count=budget,children_per_token=children,num_gaussians=budget*children,**plan['diagnostics'])
    if hasattr(native,'sp_centers'):
        state=native.sp_centers.last
        fraction=float(state['fallback'].float().mean())
        record.update(fallback_fraction=fraction,constrained_fraction=1-fraction,
            residual_limit_mean=float(state['limit'].mean()),reliability_mean=float(state['reliability'].mean()))
        assert fraction<.5,'Most anchors bypass support; refuse formal run'
        bound=state['limit'][...,None] if 'owner' in state else state['limit'][:,:,None,None]
        assert (state['residual'].abs()<=bound+1e-6).all()
        if 'owner' in state:
            assert state['quotas'].sum(-1).eq(64).all()
            assert state['weights'][~state['allowed']].eq(0).all()
            assert state['allowed'].any(-1).all()
            record.update(component_count_mean=float(state['component_count'].float().mean()),multi_component_fraction=float((state['component_count']>1).float().mean()),cross_component_weight=0.,child_extent_mean=float(state['centers'].std(-2).norm(dim=-1).mean()))
            if model._anchor_smoke:
                torch.save(state,root/f'SURFACE_STATE_{step+1}_rank{int(os.environ["RANK"]):02d}.pt')
        # Forward captured from the actual final geometry tokens, without any Target access.
        args=native._sp_last_inputs
        shifted=list(args);shifted[4]=args[4]+.1*args[3][:,:,None,None]*torch.tensor([1.,0.,0.],device=owner.device)
        with torch.no_grad():
            baseline=native.sp_centers(*args)
            intervention=native.sp_centers(*shifted)
        native.sp_centers.last=state
        effect=float((baseline-intervention).abs().mean())
        assert effect>0
        record['support_shift_center_mean_abs']=effect
    (root/f'SUPERPOINT_{step+1}_rank{int(os.environ["RANK"]):02d}.json').write_text(json.dumps(record,indent=2))
