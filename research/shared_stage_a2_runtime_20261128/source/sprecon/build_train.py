"""Mechanical adaptation of the sealed B0 trainer; no optimizer/loss/sampler changes."""
from pathlib import Path

def generate(source, destination):
    text=Path(source).read_text()
    text=text.replace('ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))',
        "import os\nROOT=Path(os.environ['SP_BASE_CODE']);sys.path.insert(0,str(ROOT))")
    text=text.replace('from scripts.qp_anchor_diagnostics import verify_anchor_output','from sprecon.validation import verify_anchor_output\nfrom sprecon.model import install')
    text=text.replace("assert cfg['code_sha']==subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()", "assert cfg['base_code_sha']=='f82acb35f7480d82342fa8b2edc46077722419d8'")
    text=text.replace("proof=initialize_adapted_zero(model,saved,cfg);del saved", "proof=initialize_adapted_zero(model,saved,cfg);del saved\n    install(model,cfg['arm'])")
    text=text.replace("        loss.backward()", """        loss.backward()
        if update_index in (0,limit-1):
            new_gradients={n:float(torch.linalg.vector_norm(p.grad,dtype=torch.float64)) if p.grad is not None else 0. for n,p in names.items() if '.sp_initializer.' in n or '.sp_centers.' in n}
            assert all(math.isfinite(v) and v>0 for v in new_gradients.values()),str(new_gradients)
            write(out/f'SUPERPOINT_GRADIENTS_{step+1}_rank{rank:02d}.json',new_gradients)
        if cfg['arm']=='B2':
            support=model.core.reconstruction.sp_centers.last
            metrics.update(support_fallback_fraction=float(support['fallback'].float().mean()),support_residual_mean=float(support['residual'].norm(dim=-1).mean()),support_limit_mean=float(support['limit'].mean()),support_weight_entropy=float(-(support['weights']*support['weights'].clamp_min(1e-12).log()).sum(-1).mean()))
        allocation=model.core.reconstruction.sp_initializer.last
        metrics.update(superpoint_count=allocation['superpoints'],repeated_anchor_fraction=allocation['repeated_anchor_fraction'],min_superpoint_points=min(allocation['point_counts']),max_superpoint_points=max(allocation['point_counts']))
        if rank==0 and (a.smoke or (step+1)%100==0):
            write(out/f'ALLOCATION_{step+1}.json',allocation)""")
    # Keep the completed live checkpoint AND the rolling optimizer for recoverability.
    text=text.replace("            (out/'checkpoint_latest.pt').unlink()", "            # Retain optimizer checkpoint for recovery/provenance.")
    Path(destination).write_text(text)
