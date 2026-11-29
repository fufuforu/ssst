"""Small heldout metrics; void predictions remain false negatives, not class0."""
import numpy as np


def array(x):return x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)


class Segmentation:
    def __init__(self):
        self.confusion=np.zeros((21,21),np.int64);self.pq=np.zeros((20,4),np.float64)
        self.gt=np.zeros(18,np.int64);self.ap={.25:[],.5:[]};self.windows=0
    def add(self,sem,ins,gt_sem,gt_ins,scores):
        before=(self.confusion.copy(),self.pq.copy(),self.gt.copy(),{k:len(v) for k,v in self.ap.items()})
        sem,ins,gs,gi=map(array,(sem,ins,gt_sem,gt_ins));valid=(gs>=0)&(gs<20)
        ps=np.where((sem>=0)&(sem<20),sem,20)
        self.confusion+=np.bincount(gs[valid]*21+ps[valid],minlength=441).reshape(21,21)
        self.windows+=1
        for cls in range(20):
            pids=[0] if cls<2 else [int(i) for i in np.unique(ins[(sem==cls)&valid]) if i>0]
            gids=[0] if cls<2 else [int(i) for i in np.unique(gi[(gs==cls)&valid]) if i>0]
            pred=[(i,(sem==cls)&valid if cls<2 else (sem==cls)&(ins==i)&valid) for i in pids]
            truth=[(i,(gs==cls)&valid if cls<2 else (gs==cls)&(gi==i)&valid) for i in gids]
            pred=[x for x in pred if x[1].any()];truth=[x for x in truth if x[1].any()]
            iou=np.zeros((len(pred),len(truth)))
            for i,(_,p) in enumerate(pred):
                for j,(_,g) in enumerate(truth):iou[i,j]=(p&g).sum()/max(1,(p|g).sum())
            matches=list(zip(*np.where(iou>.5)))
            self.pq[cls]+=[sum(iou[i,j] for i,j in matches),len(matches),len(pred)-len(matches),len(truth)-len(matches)]
            if cls<2:continue
            self.gt[cls-2]+=len(truth)
            for threshold,rows in self.ap.items():
                used=set()
                for i in sorted(range(len(pred)),key=lambda i:-scores.get(pred[i][0],0.)):
                    choices=[j for j in range(len(truth)) if j not in used]
                    best=max(choices,key=lambda j:iou[i,j]) if choices else None
                    hit=best is not None and iou[i,best]>=threshold
                    if hit:used.add(best)
                    rows.append((cls-2,scores.get(pred[i][0],0.),bool(hit)))
        local=Segmentation();local.confusion=self.confusion-before[0];local.pq=self.pq-before[1];local.gt=self.gt-before[2];local.windows=1
        local.ap={k:rows[before[3][k]:] for k,rows in self.ap.items()}
        return local.result()
    def result(self):
        inter=self.confusion.diagonal()[:20];union=self.confusion[:20].sum(1)+self.confusion[:,:20].sum(0)-inter
        iou=np.divide(inter,union,out=np.full(20,np.nan),where=union>0)
        den=self.pq[:,1]+.5*(self.pq[:,2]+self.pq[:,3]);pq=np.divide(self.pq[:,0],den,out=np.full(20,np.nan),where=den>0)
        result=dict(semantic_mIoU=float(np.nanmean(iou)) if np.isfinite(iou).any() else None,panoptic_PQ=float(np.nanmean(pq)) if np.isfinite(pq).any() else None,windows=self.windows,gt_instances=int(self.gt.sum()))
        for threshold,rows in self.ap.items():
            means=[]
            for cls in range(18):
                if not self.gt[cls]:continue
                items=sorted((r for r in rows if r[0]==cls),key=lambda r:-r[1])
                tp=np.cumsum([r[2] for r in items]);fp=np.cumsum([not r[2] for r in items])
                recall=tp/self.gt[cls];precision=tp/np.maximum(tp+fp,1)
                means.append(np.mean([max(precision[recall>=r],default=0) for r in np.linspace(0,1,101)]))
            result['AP'+str(int(threshold*100))]=float(np.mean(means)) if means else None
        return result


class Streaming:
    def __init__(self):
        self.previous={};self.seen_gt=set();self.seen_pred=set();self.matched_gt=set()
        self.switches=0;self.checks=0;self.discovery_tp=0;self.discovery_pred=0;self.discovery_gt=0;self.duplicates=0
    def add(self,sem,ins,gt_sem,gt_ins):
        ps,pi,gs,gi=map(array,(sem,ins,gt_sem,gt_ins));valid=(gs>=0)&(gs<20)
        gt=[int(i) for i in np.unique(gi[(gs>=2)&valid]) if i>0]
        pred=[int(i) for i in np.unique(pi[(ps>=2)&(ps<20)&valid]) if i>0]
        newborn_gt=set(gt)-self.matched_gt
        new_pred=set(pred)-self.seen_pred
        self.discovery_gt+=len(newborn_gt);self.discovery_pred+=len(new_pred)
        discoveries=set()
        for iid in gt:
            g=(gi==iid)&(gs>=2)&valid
            candidates=[]
            for pid in pred:
                p=(pi==pid)&(ps>=2)&(ps<20)&valid
                cls_match=int(np.bincount(ps[p],minlength=20).argmax())==int(np.bincount(gs[g],minlength=20).argmax())
                value=(p&g).sum()/max(1,(p|g).sum()) if cls_match else 0.
                candidates.append((value,pid))
            quality,pid=max(candidates,default=(0.,0))
            if quality>=.5:
                if iid in self.previous:self.checks+=1;self.switches+=int(self.previous[iid]!=pid)
                self.previous[iid]=pid;self.matched_gt.add(iid)
                if pid in new_pred and iid in newborn_gt:discoveries.add(iid)
            # A new confident mask mostly covering an already represented GT
            # is an operational duplicate, including fixed-slot V4 predictions.
            supporting=[]
            for pid0 in new_pred:
                p=(pi==pid0)&valid
                if p.any() and (p&g).sum()/p.sum()>=.5:supporting.append(pid0)
            self.duplicates+=len(supporting) if iid not in newborn_gt else max(0,len(supporting)-1)
        self.discovery_tp+=len(discoveries);self.seen_pred.update(pred);self.seen_gt.update(gt)
    def counts(self):return dict(id_switches=self.switches,identity_checks=self.checks,discovery_tp=self.discovery_tp,
        discovery_pred=self.discovery_pred,discovery_gt=self.discovery_gt,duplicate_births=self.duplicates,
        discovered_objects=len(self.matched_gt),observed_objects=len(self.seen_gt))
