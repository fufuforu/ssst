"""Context-only geometry validity and fail-closed, overflow-safe branch clipping."""
import math
import torch


def renderable_context_geometry(geometry,near=.015,far=15.):
    """Mask predicted camera-depth outside the SAME fixed rendering frustum.

    Preserve depths/poses/features/units. No GT depth/pose or scene scale fitting.
    Invalid points are unavailable for seeds, lifted geometry and geometric priors.
    """
    depth=geometry['depth'];points=geometry['points'];confidence=geometry['confidence']
    valid=(torch.isfinite(depth)&(depth>=near)&(depth<=far)).squeeze(2)
    valid=valid&torch.isfinite(points).all(-1)&torch.isfinite(confidence.squeeze(2))
    counts=valid.flatten(2).sum(-1)
    if (counts==0).any() or int(counts.sum())<1024:raise ValueError('Insufficient renderable predicted Context geometry; no fabricated/fitted fallback')
    masked=points.masked_fill(~valid[...,None],float('nan'))
    audit=dict(validity='predicted_Context_camera_depth_and_confidence_finite',near_public=near,far_public=far,
               physical_near_m=near/.15,physical_far_m=far/.15,valid_points_per_view=counts.detach().cpu().tolist(),
               rejected_points_per_view=(valid.shape[-2]*valid.shape[-1]-counts).detach().cpu().tolist(),GT_pose_or_depth_used=False)
    return dict(geometry,points=masked),audit


def supported_chamfer_cloud(points,confidence,limit=4096):
    """Use the same per-view confidence support as seed_anchors (retain top80%).

    The prior must not pull visible anchors toward low-confidence depth tails
    that anchor initialization deliberately excludes. Sampling and factor4 are
    unchanged; the entire scene and all supervised images remain in training.
    """
    conf=confidence.squeeze(2);valid=torch.isfinite(points).all(-1)&torch.isfinite(conf)
    support=torch.zeros_like(valid)
    for b in range(len(points)):
        for v in range(points.shape[1]):
            vals=conf[b,v][valid[b,v]]
            if not vals.numel():raise ValueError('Empty renderable Context support')
            support[b,v]=valid[b,v]&(conf[b,v]>=vals.quantile(.2))
    cloud=points[support]*4.
    if not len(cloud):raise ValueError('No supported Chamfer points')
    return cloud[torch.linspace(0,len(cloud)-1,limit,device=cloud.device).long()]


def clip_independent_branches(optimizer,max_norm=1.):
    """Accumulate L2 in FP64; keep finite checks and independent branch norm1.

    No skip, NaN replacement or acceptance of nonfinite gradients. Float32
    gradient squares can overflow even when individual gradients are finite.
    """
    families={};norms={}
    for family in ['reconstruction','understanding']:
        params=[p for group in optimizer.param_groups if group['family']==family for p in group['params'] if p.grad is not None]
        families[family]=params
        if not params:norms[family]=torch.tensor(0.,dtype=torch.float64);continue
        pieces=[torch.linalg.vector_norm(p.grad,ord=2,dtype=torch.float64) for p in params]
        norms[family]=torch.linalg.vector_norm(torch.stack(pieces),ord=2)
        if not bool(torch.isfinite(norms[family])):raise FloatingPointError('Nonfinite gradients in '+family+'; FP64 norm also nonfinite')
    for family,params in families.items():
        if params:
            coefficient=(max_norm/(norms[family]+1e-6)).clamp(max=1.).to(device=params[0].grad.device,dtype=params[0].grad.dtype)
            torch._foreach_mul_([p.grad for p in params],coefficient)
    return {family:float(norm) for family,norm in norms.items()}


def gradient_failure_details(named_parameters):
    bad=[]
    for name,p in named_parameters.items():
        if p.grad is None:continue
        g=p.grad.detach();finite=torch.isfinite(g)
        if not bool(finite.all()):bad.append(dict(parameter=name,shape=list(g.shape),nan=int(torch.isnan(g).sum()),positive_inf=int(torch.isposinf(g).sum()),negative_inf=int(torch.isneginf(g).sum())))
    return bad
