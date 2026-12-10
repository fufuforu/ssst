"""User-selected v4 metric definitions, model-independent predicted identity IDs."""
import numpy as np


def scope_metrics(pred_sem,pred_ids,gt_sem,gt_ids):
    ps,pi,gs,gi=[np.asarray(x,dtype=np.int64) for x in [pred_sem,pred_ids,gt_sem,gt_ids]]
    if not (ps.shape==pi.shape==gs.shape==gi.shape) or ps.ndim!=3:raise ValueError('Expected matching [V,H,W] maps')
    if ps.min()<0 or ps.max()>20 or gs.min()<0 or gs.max()>20:raise ValueError('Use common semantic0=void,1..20=ScanNet')
    if pi.min()<0 or gi.min()<0:raise ValueError('Negative instance ID')
    frames=[]
    for p,g in zip(ps,gs):
        conf=np.bincount((g*21+p).ravel(),minlength=441).reshape(21,21)
        inter=conf.diagonal();union=conf.sum(0)+conf.sum(1)-inter
        cls=np.flatnonzero(union[3:]>0)+3
        frames.append(dict(intersections=inter[1:].tolist(),unions=union[1:].tolist(),
            mIoU18=float(np.mean(inter[cls]/union[cls])) if len(cls) else None))
    gtvalues=np.unique(gi[(gs>=3)&(gs<=20)&(gi>0)])
    # Native StreamID predictions already set Stuff IDs to0. This explicit
    # candidate filter also permits exact replay of SIU3R's fused Stuff IDs.
    predvalues=np.unique(pi[(ps>=3)&(ps<=20)&(pi>0)])
    ng=len(gtvalues);nq=len(predvalues);views=len(ps)
    pa=np.zeros((views,nq),dtype=np.int64);ga=np.zeros((views,ng),dtype=np.int64);intersection=np.zeros((views,ng,nq),dtype=np.int64)
    classes=[]
    for iid in gtvalues:
        labels=np.unique(gs[(gi==iid)&(gs>=3)&(gs<=20)])
        if len(labels)!=1:raise ValueError('GT ID changes semantic class')
        classes.append(int(labels[0]))
    query_classes=[]
    for iid in predvalues:
        labels,counts=np.unique(ps[pi==iid],return_counts=True);query_classes.append(int(labels[np.argmax(counts)]))
    for t in range(views):
        gm=np.zeros(gs[t].shape,dtype=np.int64);pm=np.zeros(ps[t].shape,dtype=np.int64)
        valid=(gs[t]>=3)&(gs[t]<=20)&(gi[t]>0);gm[valid]=np.searchsorted(gtvalues,gi[t][valid])+1
        # All pixels with selected ID enter its predicted mask, including GT void.
        valid=np.isin(pi[t],predvalues) & (pi[t]>0)
        if nq:pm[valid]=np.searchsorted(predvalues,pi[t][valid])+1
        cross=np.bincount((gm*(nq+1)+pm).ravel(),minlength=(ng+1)*(nq+1)).reshape(ng+1,nq+1)
        ga[t]=cross[1:].sum(1);pa[t]=cross[:,1:].sum(0);intersection[t]=cross[1:,1:]
    visible=ga>0;nv=visible.sum(0);union=ga[:,:,None]+pa[:,None,:]-intersection
    ious=np.divide(intersection,union,out=np.zeros_like(intersection,dtype=float),where=union>0)
    scores=(ious*visible[:,:,None]).sum(0)/np.maximum(nv[:,None],1)
    rows=[]
    for i,iid in enumerate(gtvalues):
        gated=scores[i]*(np.array(query_classes)==classes[i])
        j=int(np.argmax(gated)) if nq and gated.max()>0 else None
        k=int(np.argmax(scores[i])) if nq and scores[i].max()>0 else None
        rows.append(dict(gt_instance=int(iid),semantic=classes[i],visible_frames=np.flatnonzero(visible[:,i]).tolist(),
            T_mIoU=float(gated[j]) if j is not None else 0.,T_mIoU_predicted_id=int(predvalues[j]) if j is not None else None,
            T_SR=int((pa[visible[:,i],k]>0).all()) if k is not None else 0,T_SR_predicted_id=int(predvalues[k]) if k is not None else None))
    return dict(semantic_frames=frames,objects=rows,num_GT_objects=ng,num_predicted_identities=nq,
        T_mIoU_sum=sum(o['T_mIoU'] for o in rows),T_SR_sum=sum(o['T_SR'] for o in rows))


def aggregate(records):
    scopes={}
    for name in ['context2','novel4','all_target6']:
        rows=[r['scopes'][name] for r in records];frames=[f for r in rows for f in r['semantic_frames']]
        values=[f['mIoU18'] for f in frames if f['mIoU18'] is not None];objects=sum(r['num_GT_objects'] for r in rows)
        rgb=[f for r in rows for f in r['rgb_frames']]
        s={k:float(np.mean([f[k] for f in rgb])) for k in ['psnr','ssim','png_fixed1_psnr','png_fixed1_ssim','png_original_default_psnr','png_original_default_ssim']}
        s['lpips']=float(np.mean([f['lpips'] for f in rgb])) if rgb and all('lpips' in f for f in rgb) else None
        s.update(mIoU=float(np.mean(values)) if values else None,T_mIoU=sum(r['T_mIoU_sum'] for r in rows)/objects if objects else None,
            T_SR=sum(r['T_SR_sum'] for r in rows)/objects if objects else None,objects=objects,frames=len(rgb),semantic_defined_frames=len(values),semantic_undefined_frames=len(frames)-len(values))
        scopes[name]=s
    return scopes
