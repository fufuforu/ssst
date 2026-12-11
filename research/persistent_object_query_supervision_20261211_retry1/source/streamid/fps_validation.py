"""Spatial and rendered diagnostics for discontinuous FPS sets.

This tests bounded scene approximation, never strict token-index equivalence.
No GT identity or Target RGB is used. Raw index comparisons remain on disk.
"""
import json
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


def spatial_correspondence(x,y):
    distance=torch.cdist(x.double(),y.double())
    a,b=linear_sum_assignment(distance.numpy())
    b=torch.as_tensor(b);d=distance[torch.as_tensor(a),b]
    scale=(x-x.mean(0)).square().sum(-1).mean().sqrt().clamp_min(.05)
    normalized=d/scale
    return b,dict(rms_scene_relative=float(normalized.square().mean().sqrt()),
        within_one_percent_scene_scale=float((normalized<=.01).float().mean()),
        max_scene_relative=float(normalized.max()),
        passed=bool(normalized.square().mean().sqrt()<=.001 and (normalized<=.01).float().mean()>=.99))


def render_difference(a,b):
    error=(a['rgb']-b['rgb']).float();mse=error.square().mean()
    psnr=float(-10*mse.clamp_min(1e-12).log10())
    alpha_mae=float((a['alpha']-b['alpha']).abs().mean())
    mask_mae=float((a['masks']-b['masks']).abs().mean())
    foreground_relative=float((a['masks'][:,:,:-1]-b['masks'][:,:,:-1]).abs().sum()/a['masks'][:,:,:-1].abs().sum().clamp_min(1e-8))
    visible=(a['alpha']> .1)&(b['alpha']> .1)&(a['depth']>0)&(b['depth']>0)
    depth_relative=float(((a['depth']-b['depth']).abs()/a['depth'].abs().clamp_min(.01))[visible].mean()) if visible.any() else None
    informative=bool(a['alpha'].mean()>1e-4 and b['alpha'].mean()>1e-4 and visible.any())
    finite=all(bool(torch.isfinite(v).all()) for r in (a,b) for v in r.values())
    return dict(rgb_psnr_between_predictions=psnr,rgb_mae=float(error.abs().mean()),alpha_mae=alpha_mae,
        soft_mask_mae=mask_mae,foreground_relative_l1=foreground_relative,depth_absrel_between_predictions=depth_relative,
        informative=informative,passed=finite and informative and psnr>=50 and alpha_mae<=.001 and mask_mae<=.001
        and foreground_relative<=.02 and depth_relative is not None and depth_relative<=.001)


@torch.no_grad()
def validate_fps_scene(model,full,streamed,run,compare):
    def save(name,x):(run/name).write_text(json.dumps(x,indent=2)+'\n')
    backbone=compare({k:v for k,v in full.items() if k.startswith('geometry/')},
        {k:v for k,v in streamed.items() if k.startswith('geometry/')})
    save('BACKBONE_PARALLEL_STREAMING.json',backbone)
    if model.renderer is None:raise RuntimeError('FPS validation requires real Gaussian renderer')
    spatial=[];renders=[];device=next(model.parameters()).device
    cumulative=[[],[]]
    for t in range(full['anchors'].shape[1]):
        index,summary=spatial_correspondence(full['anchors'][0,t],streamed['anchors'][0,t])
        summary['source_order_equal']=bool(torch.equal(full['anchor_source'][0,t],streamed['anchor_source'][0,t]))
        summary['matched_token_relative_l2']=float((full['tokens'][0,t]-streamed['tokens'][0,t,index]).norm()/full['tokens'][0,t].norm().clamp_min(1e-8))
        spatial.append(summary)
        # Object queries have no persistent identity. Match by their feature
        # similarity for mask comparison; record both aligned and native order.
        x=F.normalize(full['object_tokens'][0,t],dim=-1);y=F.normalize(streamed['object_tokens'][0,t],dim=-1)
        _,permutation=linear_sum_assignment((1-x@y.T).numpy());permutation=torch.as_tensor(permutation)
        channels=permutation  # every native membership channel is already a query
        camera=full['geometry/c2w'][:,t:t+1].to(device)
        k=full['geometry/intrinsics'][:,t:t+1].to(device).clone();k[...,:2,:]*=model.c.image_size/model.c.backbone_size
        rendered=[];native=None
        for mode,result in enumerate((full,streamed)):
            gs=result['gaussians'][:,t].to(device);membership=result['gaussian_membership'][:,t].to(device)
            cumulative[mode].append(gs)
            if mode:
                native=model.renderer(gs,membership,camera,k)
                membership=membership[...,channels.to(device)]
            rendered.append(model.renderer(gs,membership,camera,k))
        local=render_difference(*rendered);local['native_query_order']=render_difference(rendered[0],native)
        local['object_query_permutation']=permutation.tolist()
        # Also render every accumulated prefix at the current observed camera.
        # VOID-only features here avoid treating frame-local queries as global IDs.
        prefix=[]
        for gs_list in cumulative:
            gs=torch.cat(gs_list,1);void=gs.new_ones(gs.shape[0],gs.shape[1],1)
            prefix.append(model.renderer(gs,void,camera,k))
        accumulated=render_difference(*prefix)
        renders.append(dict(frame=t,local=local,accumulated=accumulated))
    report=dict(passed=backbone['passed'] and all(x['passed'] for x in spatial)
        and all(x['local']['passed'] and x['local']['native_query_order']['passed'] and x['accumulated']['passed'] for x in renders),
        interpretation='Bounded FPS scene approximation, NOT strict per-token equivalence or tracking accuracy',
        spatial=spatial,rendered=renders,thresholds=dict(anchor_rms_scene_relative=.001,anchor_fraction_within_1percent=.99,
            rgb_psnr=50,alpha_mae=.001,mask_mae=.001,foreground_relative_l1=.02,depth_absrel=.001),
        target_rgb_used=False,gt_id_used=False)
    save('FPS_SCENE_CONSISTENCY.json',report)
    return report
