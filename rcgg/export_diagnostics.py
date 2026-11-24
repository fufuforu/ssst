"""Offline GT diagnostics after generation only; Context forward has already ended."""
from pathlib import Path
import json,time
import numpy as np
import torch
from rcgg.audit import summarize
from stagea_gain.metrics import unproject,normals,surface,geometry,utilization
from scipy.spatial import cKDTree

SELECTED=[0,1,293,294,524,525,770,771,1015,1016,1268,1269,1538,1539,1848,1849]

def capture(model,pred,batch,render,index,name,root):
    if index not in SELECTED:return
    from stagea.local_probe import contribution
    from tokengs.rendering.sh1 import SH1Renderer
    native=model.core.reconstruction
    s=native.rcgg.last[0];folder=Path(root)/'rcgg_diagnostics'/f'{index:04d}';folder.mkdir(parents=True,exist_ok=False)
    torch.save(s,folder/'RESPONSIBILITY.pt')
    g=pred['gaussians'].detach();anchors=native.anchor_seed['mu'][0].cpu().numpy()/4/.15
    depth=batch['depth_gt_m_all'][0,:,0].cpu().numpy();cam=batch['cam_view_all'];intr=batch['intrinsics_all']
    pose=np.linalg.inv(cam[0].cpu().numpy().transpose(0,2,1));points=unproject(depth,pose,intr[0].cpu().numpy());normal=normals(points,depth);surf,sn=surface(points,normal)
    gm=g[0].cpu().numpy().astype(float);gm[:,:3]/=.15;gm[:,4:7]/=.15
    spacing=cKDTree(anchors).query(anchors,k=7)[0][:,-1]
    metric,token,aux=geometry(gm,anchors,spacing,surf,sn,16)
    pointmap_error=cKDTree(surf).query(s['observations'].cpu().numpy()/4/.15)[0]
    metric['pointmap_to_GT_surface_m_mean']=float(pointmap_error.mean()) if len(pointmap_error) else None
    metric['pointmap_to_GT_surface_m_p95']=float(np.quantile(pointmap_error,.95)) if len(pointmap_error) else None
    obs_error=torch.as_tensor(pointmap_error,device=g.device,dtype=torch.float32)
    weight=s['effective_weights'];assigned=torch.zeros(len(g[0]),device=g.device).index_add_(0,s['indices'].flatten(),(weight*obs_error[:,None]).flatten())/s['mass'].flatten().clamp_min(1e-8)
    aux['assigned_pointmap_error_m']=assigned.cpu().numpy()
    from scipy.stats import spearmanr
    valid=s['valid'].flatten().cpu().numpy();err=assigned.cpu().numpy()
    for key,values in [('position',s['position_delta'].norm(dim=-1).cpu().numpy()),('scale',s['scale_log_delta'].abs().mean(-1).cpu().numpy()),('opacity',s['opacity_delta'].abs().flatten().cpu().numpy()),('GS_surface_distance',aux['gs_surface_distance_m'])]:
        corr=float(spearmanr(err[valid],values[valid]).statistic) if valid.sum()>2 and np.std(err[valid])>0 and np.std(values[valid])>0 else float('nan')
        metric['pointmap_error_vs_'+key+'_spearman']=corr if np.isfinite(corr) else None

    from tokengs.options import config_defaults
    renderer=SH1Renderer(config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=6,znear=.015,zfar=15.))
    mass=torch.stack([contribution(renderer,g,cam[:,v:v+1],intr[:,v:v+1])[0] for v in range(6)])
    np.save(folder/'RENDERER_CONTRIBUTION.npy',mass.cpu().numpy())
    # Offline scalar maps use the same final Gaussian geometry and cameras.
    fields=dict(support=torch.log1p(s['mass'].flatten()),competition=s['competition'].flatten(),position=s['position_delta'].norm(dim=-1),scale=s['scale_log_delta'].mean(-1),opacity=s['opacity_delta'].flatten())
    maps={}
    for key,values in fields.items():
        rr=renderer.render_feature_channels(g,values[None,:,None],cam,intr)
        maps[key]=(rr['images_pred']/rr['alphas_pred'].clamp_min(1e-8)).detach().cpu().numpy()
    np.savez_compressed(folder/'RESPONSIBILITY_MAPS.npz',**maps)
    for split,weights in [('context',mass[:2].sum(0)),('novel',mass[2:].sum(0))]:metric.update({split+'_'+k:v for k,v in utilization(weights.cpu().numpy(),16,aux).items()})
    np.savez_compressed(folder/'GEOMETRY.npz',**aux)
    torch.save(dict(rgb=render['images_pred'].detach().cpu(),depth=render['depths_pred'].detach().cpu()/.15,gt_rgb=batch['images_all'].detach().cpu(),gt_depth=batch['depth_gt_m_all'].detach().cpu(),cam=cam.cpu(),intrinsics=intr.cpu(),gaussians=g.cpu(),anchors=anchors),folder/'RENDERS.pt')
    (folder/'SUMMARY.json').write_text(json.dumps(dict(index=index,name=name,responsibility=summarize(s),geometry=metric),indent=2))
