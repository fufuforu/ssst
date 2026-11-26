# SPDX-License-Identifier: Apache-2.0
"""A2 candidate extraction/panoptic assembly + dataset-level confusion, COCO AP and PQ counts."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


class Metrics:
    def __init__(self):
        from torchmetrics.detection.mean_ap import MeanAveragePrecision
        self.ap=MeanAveragePrecision(iou_type='segm',sync_on_compute=False)
        self.confusion=np.zeros((20,21),np.int64)
        self.pq=np.zeros((20,4),np.float64)
        self.count=0

    def add(self,pred,render,truth,indices):
        from scripts.eval_object_locus_v3_set import _targets,_prediction_candidate_data
        from scripts.export_object_locus_v3_set_official import assemble_panoptic
        sem=truth['semantic'][indices].cpu();ins=truth['instance'][indices].cpu()
        pclass=pred['p_class'].detach().cpu().clone()
        active=pred['active_mask'].detach().cpu()
        pclass[~active]=0;pclass[...,-1][~active]=1
        regions=render['region_mass'].detach().cpu();alpha=render['alpha'].detach().cpu()
        scores=render['semantic_scores'].detach().cpu()
        valid,targets=_targets(sem,ins)
        n=pclass.shape[1]
        _,_,_,_,candidates=_prediction_candidate_data(regions[0,:,:n],alpha[0,:,0],pclass[0])
        h,w=sem.shape[-2:]
        pmasks=torch.stack([r['pred_mask']&valid for r in candidates]) if candidates else torch.empty(0,len(indices),h,w,dtype=torch.bool)
        gmasks=torch.stack([r[2] for r in targets]) if targets else torch.empty(0,len(indices),h,w,dtype=torch.bool)
        self.ap.update([dict(masks=pmasks.reshape(len(candidates),len(indices)*h,w),
                             scores=torch.tensor([r['score'] for r in candidates]),labels=torch.tensor([r['class'] for r in candidates],dtype=torch.long))],
                       [dict(masks=gmasks.reshape(len(targets),len(indices)*h,w),labels=torch.tensor([r[0] for r in targets],dtype=torch.long))])
        raw=scores[0].argmax(1);raw=torch.where(alpha[0,:,0]>.05,raw,torch.full_like(raw,20))
        encoded=(sem[valid]*21+raw[valid]).numpy()
        self.confusion+=np.bincount(encoded,minlength=420).reshape(20,21)
        if n:
            pansem,panins,_=assemble_panoptic(dict(region_mass=regions,alpha=alpha,p_class=pclass,semantic_scores=scores))
        else:
            strength,pansem=regions[0].max(1)
            pansem=torch.where((strength>=.5)&(alpha[0,:,0]>.05),pansem,torch.full_like(pansem,20))
            panins=torch.zeros_like(raw)
        # Same IoU>0.5 criterion as A2, aggregate counts before class means.
        for view in range(len(indices)):
            for cls in range(20):
                def masks(s,i):
                    ids=[0] if cls<2 else torch.unique(i[(s==cls)&valid[view]&(i>0)]).tolist()
                    return [(s==cls)&valid[view]&((i==iid) if cls>=2 else torch.ones_like(s,dtype=torch.bool)) for iid in ids
                            if bool(((s==cls)&valid[view]&((i==iid) if cls>=2 else True)).any())]
                gt=masks(sem[view],ins[view]);pr=masks(pansem[view],panins[view])
                iou=np.zeros((len(pr),len(gt)))
                for i,p in enumerate(pr):
                    for j,g in enumerate(gt):iou[i,j]=float((p&g).sum()/(p|g).sum().clamp_min(1))
                matched=[]
                if iou.size:
                    row,col=linear_sum_assignment(-iou)
                    matched=[iou[i,j] for i,j in zip(row,col) if iou[i,j]>.5]
                self.pq[cls]+=[sum(matched),len(matched),len(pr)-len(matched),len(gt)-len(matched)]
        self.count+=1

    def result(self):
        ap=self.ap.compute()
        inter=self.confusion[:,:20].diagonal()
        union=self.confusion.sum(1)+self.confusion[:,:20].sum(0)-inter
        iou=np.divide(inter,union,out=np.full(20,np.nan),where=union>0)
        denominator=self.pq[:,1]+.5*(self.pq[:,2]+self.pq[:,3])
        pq=np.divide(self.pq[:,0],denominator,out=np.full(20,np.nan),where=denominator>0)
        sq=np.divide(self.pq[:,0],self.pq[:,1],out=np.zeros(20),where=self.pq[:,1]>0)
        rq=np.divide(self.pq[:,1],denominator,out=np.zeros(20),where=denominator>0)
        result=dict(semantic_miou=float(np.nanmean(iou)),panoptic_pq=float(np.nanmean(pq)),
                    instance_map=float(ap['map']),instance_ap50=float(ap['map_50']),
                    panoptic_sq=float(sq[denominator>0].mean()),panoptic_rq=float(rq[denominator>0].mean()),windows=self.count)
        return {k:(v if np.isfinite(v) and (not k.startswith('instance_') or v>=0) else None) for k,v in result.items()}
