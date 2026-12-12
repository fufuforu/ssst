"""Posthoc metrics only; never influence production routing or candidate gates."""
import numpy as np
import torch

class StateDiagnostics:
    def __init__(self):
        self.history={};self.last={};self.word_gt={};self.seen=set();self.missing=set();self.missed_visible=set()
        self.counts=dict(frames=0,GT_visible=0,recalled50=0,ID_switches=0,ID_retained=0,ID_comparisons=0,
            history_miss_recovered=0,history_miss_opportunities=0,unobserved_deleted=0,wrong_associations=0,association_comparisons=0,NEW_TP=0,NEW_predicted=0,NEW_actual=0,
            duplicate_query_pairs=0,historical_current_duplicate_pairs=0,query_pairs=0,
            duplicate_commit_attempts=0,duplicate_commits=0,recovered_after_gap=0,reappearance_count=0,
            unobserved_retained=0,unobserved_changed=0,membership_iou_sum=0.,membership_iou_count=0,
            same_gt_ID_conflicts=0,different_gt_ID_conflicts=0)
        self.ap=[];self.gt_counts={};self.state_sets={};self.quality=[];self.previous_states={};self.active_state_counts=[]
        self.filter_stage_counts={}
    @torch.no_grad()
    def add(self,out,semantic,instance,states):
        sem=semantic.long();ins=instance.long();valid=(sem>=0)&(sem<20)
        gt_ids=ins[(sem>=2)&valid&(ins>0)].unique().tolist();visible=set(gt_ids)
        gt_classes={g:int(sem[(ins==g)&valid].mode().values) for g in gt_ids}
        for g,cls in gt_classes.items():self.gt_counts[cls]=self.gt_counts.get(cls,0)+1
        masks=(out['local_render']['masks'][0,0]>=.5)&(out['local_render']['alpha'][0,0,0]>.05)
        p=out['class_logits'][0,0].softmax(-1);confidence,classes=p.max(-1)
        kept=out['local_prediction']['kept'];meta=out['query_support'][0];nh=len(meta.get('persistent_ids',()))
        allvalid=out['query_valid'][0,0].clone();allvalid[list(meta['stuff_indices'])]=False
        # Include historical rows even if marked currently invalid, to expose
        # duplicate predictions before final suppression (report eligibility).
        candidate=(classes>=2)&(classes<20)&(confidence>=.05)&masks.flatten(1).any(-1)
        candidate[list(meta['stuff_indices'])]=False
        labels={};ious={}
        for q in candidate.nonzero().flatten().tolist():
            best=0.;raw=0
            for g in gt_ids:
                truth=(ins==g)&valid;iou=float(((masks[q]&truth)&valid).sum()/((masks[q]|truth)&valid).sum().clamp_min(1))
                if iou>best:best=iou;raw=g
            labels[q]=raw;ious[q]=best
        qs=candidate.nonzero().flatten().tolist()
        # Posthoc GT recall at each actual production filter stage. No extra
        # rendering or GT-dependent forward decisions are introduced.
        for name,eligible in out.get('filter_stages',{}).items():
            recalled={labels[q] for q in qs if bool(eligible[q]) and ious[q]>=.5 and labels[q] in gt_classes and int(classes[q])==gt_classes[labels[q]]}
            row=self.filter_stage_counts.setdefault(name,dict(GT_visible=0,recalled50=0,candidates=0))
            row['GT_visible']+=len(gt_ids);row['recalled50']+=len(recalled);row['candidates']+=int(eligible.sum())
        for i,q in enumerate(qs):
            for r in qs[:i]:
                self.counts['query_pairs']+=1
                overlap=float((masks[q]&masks[r]).sum()/(masks[q]|masks[r]).sum().clamp_min(1))
                duplicate=overlap>=.5 and int(classes[q])==int(classes[r])
                self.counts['duplicate_query_pairs']+=int(duplicate)
                self.counts['historical_current_duplicate_pairs']+=int(duplicate and ((q<nh)!=(r<nh)))
        predictions=kept.nonzero().flatten().tolist();best_by_gt={};born={};new_gt_matched=set()
        for q in predictions:
            word=int(out['global_ids'][q]);g=labels.get(q,0);iou=ious.get(q,0.)
            isnew=word not in self.history;born[q]=isnew;self.counts['NEW_predicted']+=int(isnew)
            if g and iou>=.5 and int(classes[q])==gt_classes[g]:
                if g not in best_by_gt or iou>best_by_gt[g][1]:best_by_gt[g]=(word,iou)
                if word in self.word_gt:
                    self.counts['association_comparisons']+=1;self.counts['wrong_associations']+=int(self.word_gt[word]!=g)
                self.word_gt.setdefault(word,g);self.state_sets.setdefault(g,set()).add(word)
                if isnew and g not in self.seen and g not in new_gt_matched:
                    self.counts['NEW_TP']+=1;new_gt_matched.add(g)
                self.counts['membership_iou_sum']+=iou;self.counts['membership_iou_count']+=1
            self.history[word]=True
        for g in gt_ids:
            if g not in self.seen:self.counts['NEW_actual']+=1
            if g in best_by_gt:
                word=best_by_gt[g][0];self.counts['recalled50']+=1
                if g in self.last:
                    self.counts['ID_comparisons']+=1;self.counts['ID_switches']+=int(self.last[g]!=word);self.counts['ID_retained']+=int(self.last[g]==word)
                if g in self.missing:self.counts['recovered_after_gap']+=1
                if g in self.missed_visible:self.counts['history_miss_recovered']+=1
                self.last[g]=word
            if g in self.missing:self.counts['reappearance_count']+=1
            if g in self.missed_visible:self.counts['history_miss_opportunities']+=1
        # Conflict diagnostics are computed on actual pre-competition groups,
        # distinguishing multiple same-GT observations from wrong-ID collisions.
        proposal=meta.get('proposed_ids')
        if proposal is not None:
            for word in proposal[proposal>=0].unique().tolist():
                group=[q for q in qs if int(proposal[q])==word and ious.get(q,0)>=.5]
                for i,q in enumerate(group):
                    for r in group[:i]:self.counts['same_gt_ID_conflicts' if labels[q]==labels[r] else 'different_gt_ID_conflicts']+=1
        # Standard confidence-ordered, class-aware one-to-one evaluation at each
        # IoU threshold. This is posthoc AP, not model identity association.
        for threshold in np.arange(.5,.951,.05):
            taken=set()
            for q in sorted(predictions,key=lambda q:(-float(confidence[q]),q)):
                cls=int(classes[q]);best=0.;target=None
                for g in gt_ids:
                    if g in taken or gt_classes[g]!=cls:continue
                    truth=(ins==g)&valid;iou=float(((masks[q]&truth)&valid).sum()/((masks[q]|truth)&valid).sum().clamp_min(1))
                    if iou>best:best=iou;target=g
                ok=target is not None and best>=threshold
                if ok:taken.add(target)
                self.ap.append(dict(threshold=round(float(threshold),2),cls=cls,score=float(confidence[q]),tp=int(ok)))
        if states is not None:
            for word,old in self.previous_states.items():
                now=states.get(word)
                if now is None:self.counts['unobserved_deleted']+=1
                if now is not None and now.last_seen==old['last_seen']:
                    self.counts['unobserved_retained']+=1
                    self.counts['unobserved_changed']+=int(not torch.equal(now.query.cpu(),old['query']))
            self.previous_states={w:dict(query=s.query.detach().cpu().clone(),last_seen=s.last_seen) for w,s in states.items()}
        if states is not None:
            active={}
            for word in states:
                if word in self.word_gt:
                    raw=self.word_gt[word];active[raw]=active.get(raw,0)+1
            self.active_state_counts.append(active)
        self.counts['duplicate_commit_attempts']+=meta.get('duplicate_update_attempts',0)
        self.counts['duplicate_commits']+=meta.get('duplicate_commits',0)
        self.counts['frames']+=1;self.counts['GT_visible']+=len(gt_ids)
        self.missing=(self.missing|self.seen)-visible;self.seen|=visible;self.missed_visible=visible-set(best_by_gt)
    def result(self):
        c=self.counts;ratio=lambda n,d:c[n]/c[d] if c[d] else None
        aps={}
        for threshold in [round(float(x),2) for x in np.arange(.5,.951,.05)]:
            values=[]
            for cls,total in self.gt_counts.items():
                rows=sorted([r for r in self.ap if r['threshold']==threshold and r['cls']==cls],key=lambda r:-r['score'])
                tp=np.cumsum([r['tp'] for r in rows]);precision=tp/np.arange(1,len(rows)+1);recall=tp/total
                values.append(float(np.mean([precision[recall>=x].max() if (recall>=x).any() else 0. for x in np.linspace(0,1,101)])))
            aps[str(threshold)]=float(np.mean(values)) if values else None
        values=[v for v in aps.values() if v is not None]
        return dict(counts=c,filter_stages=self.filter_stage_counts,state_retention_measured=bool(self.previous_states),ratios=dict(instance_recall50=ratio('recalled50','GT_visible'),ID_retention=ratio('ID_retained','ID_comparisons'),wrong_association_rate=ratio('wrong_associations','association_comparisons'),NEW_precision=ratio('NEW_TP','NEW_predicted'),NEW_recall=ratio('NEW_TP','NEW_actual'),duplicate_query_pair_rate=ratio('duplicate_query_pairs','query_pairs'),reappearance_recovery=ratio('recovered_after_gap','reappearance_count'),history_miss_recovery=ratio('history_miss_recovered','history_miss_opportunities'),membership_mask_iou=ratio('membership_iou_sum','membership_iou_count')),mask_AP=float(np.mean(values)) if values else None,mask_AP50=aps.get('0.5'),AP_by_IoU=aps,persistent_states_per_GT={str(g):len(words) for g,words in self.state_sets.items()},active_state_counts_per_frame=self.active_state_counts,AP_rows=self.ap,GT_counts=self.gt_counts)
