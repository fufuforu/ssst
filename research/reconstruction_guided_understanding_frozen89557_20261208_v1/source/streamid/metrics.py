"""Explicit definitions; identity scores retain predicted persistent IDs across steps."""
import numpy as np
import torch


class SegmentationMetrics:
    def __init__(self):
        self.confusion=np.zeros((20,21),np.int64);self.pq=np.zeros((20,4),np.float64)
        self.gt_counts=np.zeros(18,np.int64);self.ap={float(round(t,2)):[] for t in np.arange(.5,1.,.05)}
        self.ap[.25]=[]
    def add(self,semantic,instance,gt_semantic,gt_instance,scores,classes):
        ps=semantic.detach().cpu().numpy();pi=instance.detach().cpu().numpy()
        gs=gt_semantic.cpu().numpy();gi=gt_instance.cpu().numpy();valid=(gs>=0)&(gs<20)
        ps=np.where((ps>=0)&(ps<20),ps,20)
        confusion=np.bincount(gs[valid]*21+ps[valid],minlength=420).reshape(20,21)
        self.confusion+=confusion
        panoptic_valid=valid&((gs<2)|(gi>0))
        def regions(sem,ins,cls):
            ids=[0] if cls<2 else [int(i) for i in np.unique(ins[(sem==cls)&panoptic_valid]) if i>0]
            output=[]
            for i in ids:
                mask=((sem==cls)&((ins==i) if cls>=2 else True)&panoptic_valid).reshape(-1)
                if mask.any():output.append((i,mask))
            return output
        for cls in range(20):
            gt=regions(gs,gi,cls);pred=regions(ps,pi,cls)
            matrix=np.zeros((len(pred),len(gt)))
            for i,(_,p) in enumerate(pred):
                for j,(_,g) in enumerate(gt):
                    matrix[i,j]=(p&g).sum()/max(1,(p|g).sum())
            matches=[]
            if matrix.size:
                from scipy.optimize import linear_sum_assignment
                row,col=linear_sum_assignment(-matrix)
                matches=[(int(i),int(j)) for i,j in zip(row,col) if matrix[i,j]>.5]
            self.pq[cls]+=np.array([sum(matrix[i,j] for i,j in matches),len(matches),len(pred)-len(matches),len(gt)-len(matches)])
            if cls<2:continue
            self.gt_counts[cls-2]+=len(gt)
            order=sorted(range(len(pred)),key=lambda i:-float(scores.get(pred[i][0],0)))
            for threshold,items in self.ap.items():
                used=set()
                for i in order:
                    choices=[j for j in range(len(gt)) if j not in used]
                    best=max(choices,key=lambda j:matrix[i,j]) if choices else None
                    hit=best is not None and matrix[i,best]>=threshold
                    if hit:used.add(best)
                    items.append((cls-2,float(scores.get(pred[i][0],0)),bool(hit)))
    def result(self):
        inter=self.confusion.diagonal();union=self.confusion.sum(0)[:20]+self.confusion.sum(1)-inter
        iou=np.divide(inter,union,out=np.full(20,np.nan),where=union>0)
        denominator=self.pq[:,1]+.5*(self.pq[:,2]+self.pq[:,3])
        pq=np.divide(self.pq[:,0],denominator,out=np.full(20,np.nan),where=denominator>0)
        ap={}
        for threshold,items in self.ap.items():
            values=[]
            for cls in range(18):
                if not self.gt_counts[cls]:continue
                rows=sorted([x for x in items if x[0]==cls],key=lambda x:-x[1])
                tp=np.cumsum([x[2] for x in rows]);fp=np.cumsum([not x[2] for x in rows])
                recall=tp/self.gt_counts[cls];precision=tp/np.maximum(tp+fp,1)
                values.append(np.mean([max(precision[recall>=r],default=0) for r in np.linspace(0,1,101)]))
            ap[threshold]=float(np.mean(values)) if values else None
        return dict(semantic_mIoU=float(np.nanmean(iou)) if np.isfinite(iou).any() else None,
            panoptic_PQ=float(np.nanmean(pq)) if np.isfinite(pq).any() else None,
            mAP_50_95=float(np.mean([v for t,v in ap.items() if t>=.5 and v is not None])) if any(v is not None for t,v in ap.items() if t>=.5) else None,
            AP50=ap.get(.5),AP25=ap.get(.25),per_class_IoU=[float(x) if np.isfinite(x) else None for x in iou],
            definition='class-aware masks flattened over scope views; 101-point AP; ignore void GT; PQ IoU>0.5')


class IdentityMetrics:
    def __init__(self):self.previous={};self.switches=0;self.comparisons=0;self.discovered=set();self.observed=set()
    def add(self,semantic,instance,gt_semantic,gt_instance):
        for iid in torch.unique(gt_instance[(gt_semantic>=2)&(gt_semantic<20)&(gt_instance>0)]).tolist():
            self.observed.add(iid);mask=(gt_instance==iid)&(gt_semantic>=2)&(gt_semantic<20)
            candidates=torch.unique(instance[mask]);best=0;quality=0.
            for pid in candidates.tolist():
                if pid<=0:continue
                predicted=instance==pid
                iou=float((predicted&mask).sum()/((predicted|mask).sum().clamp_min(1)))
                if iou>quality:quality=iou;best=pid
            if quality<.5:continue
            self.discovered.add(iid)
            if iid in self.previous:
                self.comparisons+=1;self.switches+=int(self.previous[iid]!=best)
            self.previous[iid]=best
    def result(self):
        return dict(ID_switches=self.switches,identity_comparisons=self.comparisons,
            identity_retention=1-self.switches/self.comparisons if self.comparisons else None,
            discovered_objects=len(self.discovered),observed_objects=len(self.observed),
            definition='GT instance tracked over time against unchanged predicted persistent IDs; IoU>=0.5 visibility match')
