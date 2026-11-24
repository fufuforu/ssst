"""Metric geometry and support metrics. Input GS/anchors are in meters."""
import numpy as np
from scipy.spatial import cKDTree

THRESHOLDS=(.02,.05,.10)

def normals(points,depth):
    out=np.full_like(points,np.nan,dtype=float)
    cross=np.cross(points[:,1:-1,2:]-points[:,1:-1,:-2],points[:,2:,1:-1]-points[:,:-2,1:-1]);length=np.linalg.norm(cross,axis=-1)
    d=depth[:,1:-1,1:-1];valid=np.isfinite(cross).all(-1)&(length>1e-10)&(d>0)
    for neighbor in [depth[:,1:-1,2:],depth[:,1:-1,:-2],depth[:,2:,1:-1],depth[:,:-2,1:-1]]:
        valid&=(neighbor>0)&(np.abs(neighbor-d)<.05*np.maximum(d,1e-6))
    mid=out[:,1:-1,1:-1];mid[valid]=cross[valid]/length[valid,None]
    return out

def unproject(depth_m,c2w_public,intrinsics):
    depth=np.asarray(depth_m,float)
    if depth.ndim==4:depth=depth[:,0]
    h,w=depth.shape[-2:];y,x=np.mgrid[:h,:w];k=np.asarray(intrinsics,float)
    ray=np.stack([((x[None]+.5-k[:,2,None,None])/k[:,0,None,None]),((y[None]+.5-k[:,3,None,None])/k[:,1,None,None]),np.ones_like(depth)],-1)
    camera=ray*depth[...,None];pose=np.asarray(c2w_public,float).copy();pose[:,:3,3]/=.15
    points=np.einsum('vij,vhwj->vhwi',pose[:,:3,:3],camera)+pose[:,None,None,:3,3]
    points[(depth<=0)|~np.isfinite(depth)]=np.nan
    return points

def surface(points,normal,voxel=.02):
    p=points[:,::2,::2].reshape(-1,3);n=normal[:,::2,::2].reshape(-1,3);good=np.isfinite(p).all(1);p=p[good];n=n[good]
    if not len(p):raise ValueError('No observed GT surface')
    keys=np.floor(p/voxel).astype(np.int64);_,ix=np.unique(keys,axis=0,return_index=True)
    return p[ix],n[ix]

def summary(x,prefix):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    return {prefix+'_mean':float(x.mean()) if len(x) else None,prefix+'_median':float(np.median(x)) if len(x) else None,prefix+'_p90':float(np.quantile(x,.9)) if len(x) else None}

def coverage(anchors,surf):
    d=cKDTree(anchors).query(surf)[0];result=summary(d,'surface_to_anchor_m')
    result.update({f'anchor_coverage_{round(t*100):02d}cm':float((d<=t).mean()) for t in THRESHOLDS})
    return result

def covariance(g):
    q=g[:,7:11];q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12);w,x,y,z=q.T
    r=np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1).reshape(-1,3,3)
    return np.einsum('nik,nk,njk->nij',r,g[:,4:7]**2,r)

def geometry(g,anchors,radius,surf,surf_normals,children,subsample_repeats=10):
    xyz=g[:,:3];assert len(g)==len(anchors)*children
    tree=cKDTree(surf);dist,nearest=tree.query(xyz)
    an_dist=tree.query(anchors)[0];result=coverage(anchors,surf);result.update(summary(an_dist,'anchor_to_surface_m'));result.update(summary(dist,'gs_to_surface_m'))
    result.update({f'gs_within_{round(t*100):02d}cm':float((dist<=t).mean()) for t in THRESHOLDS})
    n=surf_normals[nearest];valid=np.isfinite(n).all(1);plane=np.full(len(xyz),np.nan);plane[valid]=np.abs(np.einsum('ij,ij->i',xyz[valid]-surf[nearest[valid]],n[valid]))
    result.update(summary(plane,'gs_to_tangent_plane_m'));result['valid_nearest_gt_normal_fraction']=float(valid.mean())
    grouped=xyz.reshape(-1,children,3);center=grouped.mean(1);spread=np.sqrt(((grouped-center[:,None])**2).sum((1,2))/(children-1))
    result.update(summary(spread,'token_dispersion_unbiased_m'));result.update(summary(spread/np.maximum(radius,1e-8),'token_dispersion_per_knn6_spacing'))
    # The count-matched null isolates placement from the trivial anchor-count effect.
    matched=[]
    for repeat in range(subsample_repeats if len(anchors)>1024 else 1):
        ids=np.random.default_rng(20261124+repeat).choice(len(anchors),min(1024,len(anchors)),replace=False)
        matched.append(coverage(anchors[ids],surf))
    for key in matched[0]:result['equal1024_'+key]=float(np.mean([r[key] for r in matched]))
    d,ix=cKDTree(xyz).query(xyz,k=2);own=np.arange(len(xyz));j=np.where(ix[:,0]!=own,ix[:,0],ix[:,1]);nn=np.linalg.norm(xyz-xyz[j],axis=1)
    result.update(summary(nn,'gs_nearest_neighbor_m'))
    for t in [.005,.01,.02]:result[f'gs_neighbor_within_{t*100:g}cm_fraction']=float((nn<t).mean())
    cov=covariance(g);delta=xyz-xyz[j];solve=np.linalg.solve(cov+cov[j]+np.eye(3)*1e-10,delta[...,None])[...,0];maha=np.einsum('ij,ij->i',delta,solve)
    dc=g[:,11:14]*.28209479177387814+.5;color=np.linalg.norm(dc-dc[j],axis=1)
    redundant=(maha<1)&(color<.05);result['overlap_and_similar_dc_fraction']=float(redundant.mean())
    tokens=[dict(token_id=int(i),gs_count=children,dispersion_unbiased_m=float(spread[i]),knn6_spacing_m=float(radius[i]),dispersion_per_knn6_spacing=float(spread[i]/max(radius[i],1e-8)),gs_surface_mean_m=float(dist.reshape(-1,children)[i].mean())) for i in range(len(anchors))]
    aux=dict(gs_surface_distance_m=dist,gs_tangent_distance_m=plane,redundancy_proxy=redundant,gs_nearest_neighbor_m=nn,token_dispersion_m=spread)
    return result,tokens,aux

def utilization(weights,children,aux):
    w=np.maximum(np.asarray(weights,float),0);total=w.sum();p=w/max(total,1e-20);nt=len(w)//children
    result=dict(total_alpha_T=float(total),gs_ess=float(total**2/max(w@w,1e-20)),gs_ess_fraction=float(total**2/max(w@w,1e-20)/len(w)),gs_effective_absolute_fraction=float((w>1e-4).mean()),gs_effective_relative_fraction=float((p>1e-6).mean()),gs_entropy_effective=float(np.exp(-np.sum(p*np.log(p+1e-30)))) if total else 0.)
    token=w.reshape(nt,children);tm=token.sum(1);te=tm**2/np.maximum((token*token).sum(1),1e-20)
    result.update(token_ess_fraction_mean=float(np.mean(te/children)),token_ess_fraction_mass_weighted=float(np.average(te/children,weights=tm)) if total else None,token_ess_global=float(total**2/max(tm@tm,1e-20)),contribution_weighted_surface_distance_m=float(p@aux['gs_surface_distance_m']) if total else None,contribution_weighted_redundancy=float(p@aux['redundancy_proxy']) if total else None)
    return result

def region_features(rgb,depth,intrinsics=None):
    gray=rgb.mean(-1);gradient=np.zeros_like(gray);gradient[1:]+=abs(gray[1:]-gray[:-1]);gradient[:,1:]+=abs(gray[:,1:]-gray[:,:-1])
    edge=np.zeros_like(depth,bool)
    for axis in [0,1]:
        a=[slice(None)]*2;b=a.copy();a[axis]=slice(1,None);b[axis]=slice(None,-1);d1=depth[tuple(a)];d2=depth[tuple(b)];e=(abs(d1-d2)>.1)&(d1>0)&(d2>0);edge[tuple(a)]|=e;edge[tuple(b)]|=e
    return gradient,edge

def region_rows(gt_rgb,gt_depth,predictions,window,room,view,tile=32,intrinsics=None):
    gradient,edge=region_features(gt_rgb,gt_depth);rows=[];normal_map=None
    if intrinsics is not None:
        points=unproject(gt_depth[None],np.eye(4)[None],np.asarray(intrinsics)[None]);normal_map=normals(points,gt_depth[None])[0]
    for y in range(0,gt_depth.shape[0],tile):
        for x in range(0,gt_depth.shape[1],tile):
            sl=(slice(y,y+tile),slice(x,x+tile));valid=gt_depth[sl]>0;g=gt_rgb[sl];d=gt_depth[sl];n=int(valid.sum())
            r=dict(room=room,window=window,view=int(view),tile_y=y//tile,tile_x=x//tile,pixels=int(d.size),valid_depth_pixels=n,texture_gradient=float(gradient[sl].mean()),depth_edge_fraction=float(edge[sl].mean()),gt_depth_std_m=float(d[valid].std()) if n else None,gt_depth_mean_m=float(d[valid].mean()) if n else None,valid_depth_fraction=n/d.size)
            if normal_map is not None:
                nn=normal_map[sl].reshape(-1,3);nn=nn[np.isfinite(nn).all(1)]
                r['normal_valid_fraction']=len(nn)/d.size;r['normal_diversity']=float(1-np.linalg.eigvalsh(nn.T@nn/len(nn))[-1]) if len(nn)>=3 else None
            for label,(rgb,depth) in predictions.items():
                error=((rgb[sl]-g)**2).mean(-1);r[label+'_rgb_mse']=float(error.mean());r[label+'_valid_rgb_mse']=float(error[valid].mean()) if n else None
                diff=abs(depth[sl]-d);r[label+'_depth_mae_m']=float(diff[valid].mean()) if n else None;r[label+'_depth_absrel']=float((diff[valid]/d[valid]).mean()) if n else None
                r[label+'_depth_coverage']=float((depth[sl][valid]>0).mean()) if n else None
            for label in ['A1','A2']:
                r[label+'_rgb_gain']=r['A0_rgb_mse']-r[label+'_rgb_mse'];r[label+'_depth_gain']=r['A0_depth_mae_m']-r[label+'_depth_mae_m'] if n else None
            rows.append(r)
    return rows
