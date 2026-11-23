"""Geometry proxies with explicit support, confidence and coordinate conventions."""
import numpy as np
from scipy.spatial import cKDTree

EPS=1e-12

def normalized(w):
    w=np.maximum(np.asarray(w,float),0)
    return w/max(w.sum(),EPS)

def plane(p,w=None):
    w=normalized(np.ones(len(p)) if w is None else w)
    c=(p*w[:,None]).sum(0);q=p-c
    e,v=np.linalg.eigh((q*w[:,None]).T@q)
    return np.maximum(e,0),v[:,0],c

def cloud_geometry(points,k=12):
    tree=cKDTree(points);d,ix=tree.query(points,k=min(k,len(points)))
    normals=[];confidence=[]
    for ids in ix:
        e,n,_=plane(points[ids]);normals.append(n);confidence.append((e[1]-e[0])/max(e[2],EPS))
    return tree,np.array(normals),np.array(confidence),np.maximum(d[:,1],1e-5)

def modes(p,w):
    """Deterministic spatial two-cluster diagnostic; no claim of surface truth."""
    w=normalized(w);a=np.argmax(np.linalg.norm(p-(p*w[:,None]).sum(0),axis=1));b=np.argmax(np.linalg.norm(p-p[a],axis=1));c=p[[a,b]].copy()
    labels=np.zeros(len(p),int)
    for _ in range(15):
        labels=np.argmin(((p[:,None]-c[None])**2).sum(-1),1)
        if len(np.unique(labels))<2:break
        c=np.array([np.average(p[labels==j],weights=w[labels==j]+EPS,axis=0) for j in [0,1]])
    return labels,c

def structure(p,w,normals,confidence,spacing):
    w=normalized(w);e,_,_=plane(p,w)
    valid=confidence>.1;reliable=float(w[valid].sum())
    tensor=np.einsum('i,ij,ik->jk',w,normals,normals)
    diversity=float(1-np.linalg.eigvalsh(tensor)[-1])
    labels,c=modes(p,w);mass=[float(w[labels==j].sum()) for j in [0,1]]
    residual=0.;ns=[]
    for j in [0,1]:
        ids=labels==j
        if ids.sum()<3:ns.append(None);continue
        ee,nn,_=plane(p[ids],w[ids]);residual+=mass[j]*ee[0];ns.append(nn)
    angle=float(np.degrees(np.arccos(np.clip(abs(ns[0]@ns[1]),0,1)))) if all(n is not None for n in ns) else 0.
    separation=float(np.linalg.norm(c[0]-c[1])/max(np.median(spacing),1e-5))
    improvement=float(np.clip(1-residual/max(e[0],EPS),0,1))
    # Global-vs-neighbor normal variation helps flag smooth curvature, but does
    # not resolve it reliably in a sparse, unorganized cloud.
    _,near=cKDTree(p).query(p,k=min(4,len(p)))
    dot=np.abs(np.einsum('ij,ikj->ik',normals,normals[near[:,1:]]))
    local=float(np.average((1-np.clip(dot,0,1)).mean(1),weights=w))
    return dict(normal_diversity=diversity,normal_reliable_mass=reliable,normal_neighbor_change=local,
                normal_global_local_ratio=diversity/max(local,.01),plane_residual_fraction=float(e[0]/max(e.sum(),EPS)),
                two_plane_improvement=improvement,two_plane_angle_deg=angle,spatial_minor_mass=min(mass),spatial_separation_spacing=separation,
                structural_proxy=diversity*reliable,
                structural_status='uncertain_sparse_support' if reliable<.5 else 'continuous_proxy_only')

def token_metrics(state,feature,geometry):
    points=state['cloud_points'].numpy().astype(float);tree,norm,conf,spacing=geometry
    t=feature['token_id'];g=state['gaussians'][0,t*64:(t+1)*64].numpy().astype(float)
    mass=state['context_per_gs_contribution'][t*64:(t+1)*64].numpy().astype(float)
    novel=state['novel_per_gs_contribution'][t*64:(t+1)*64].numpy().astype(float)
    w=normalized(mass);centers=g[:,:3];anchor=state['anchors'][0,t].numpy()/4
    distance,ix=tree.query(centers,k=min(8,len(points)))
    pointweight=np.bincount(ix.ravel(),weights=np.repeat(w/ix.shape[1],ix.shape[1]),minlength=len(points))
    ids=np.flatnonzero(pointweight>0);pw=normalized(pointweight[ids]);p=points[ids]
    out=structure(p,pw,norm[ids],conf[ids],spacing[ids])
    _,anchorix=tree.query(anchor,k=min(64,len(points)));anchorix=np.atleast_1d(anchorix)
    ae,_,_=plane(points[anchorix]);ge,_,_=plane(centers,w)
    dist,_=cKDTree(centers[mass>1e-4] if (mass>1e-4).any() else centers).query(p)
    scale=float(np.average(g[:,4:7].max(1),weights=w+EPS))
    ratio=dist/np.maximum(spacing[ids],scale)
    out.update(coverage_gap_proxy=float(np.average(ratio>2,weights=pw)),coverage_distance_spacing=float(np.average(ratio,weights=pw)),
               contribution_ess=float(1/max((w*w).sum(),EPS)),contribution_entropy=float(-(w*np.log(w+EPS)).sum()),
               context_mass=float(mass.sum()),novel_mass=float(novel.sum()),effective_gs=int((mass>1e-4).sum()),
               low_contribution_fraction=float((mass<=1e-4).mean()),new_candidate_support_points=len(ids),
               gs_plane_residual_fraction=float(ge[0]/max(ge.sum(),EPS)),anchor_plane_residual_fraction=float(ae[0]/max(ae.sum(),EPS)),
               anchor_contribution_support_jaccard=float(len(set(anchorix)&set(ids))/max(len(set(anchorix)|set(ids)),1)),
               anchor_gs_distance_spacing=float(np.linalg.norm(anchor-(centers*w[:,None]).sum(0))/max(np.median(spacing[ids]),1e-5)),
               gs_cloud_distance_spacing=float(np.average(distance[:,0]/spacing[ix[:,0]],weights=w+EPS)),
               scale_to_cloud_spacing=scale/max(np.median(spacing[ids]),1e-5),
               gs_center_dispersion=float(np.sqrt(np.average(((centers-(centers*w[:,None]).sum(0))**2).sum(1),weights=w+EPS))),
               context_texture_gradient=feature['context_texture_gradient'],oracle_gt_depth_edge_fraction=feature['oracle_gt_depth_edge_fraction'],
               oracle_novel_mse=feature['oracle_novel_mse'],selection_labels=';'.join(feature['selected_labels']))
    return out
