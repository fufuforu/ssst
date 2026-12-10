"""Prediction-first identity metrics. Unknown and polluted history stay explicit."""
import torch
from streamid.losses import frame_loss

def compact(output,head,used):
    ids,debug=head.assign(output,used)
    geo=output.get('geometry')
    return dict(ids=ids.detach().cpu(),p_new=output['p_new'].detach().cpu(),
        words=output['words'].detach().cpu(),old_prob=output['old_prob'].detach().cpu(),
        gate_threshold=head.threshold,debug=debug,geometry=None if geo is None else geo.detach().cpu())

@torch.no_grad()
def annotate(model,frames,semantic,instance):
    rows=[]
    for t,f in enumerate(frames):
        r=frame_loss(f['class_logits'][0,0],f['local_render']['masks'][0,0],semantic[t],instance[t],model.c,f['query_valid'][0,0],f['query_support'][0])
        label=r['matched_ids'].clone();reliable=torch.zeros_like(label,dtype=torch.bool)
        qi,ki=r['positive_queries'],r['positive_gt_columns']
        if len(qi):
            pm=(f['local_render']['masks'][0,0,qi]>=.5)&(f['local_render']['alpha'][0,0,0]>.05)
            truth=r['gt']['masks'][ki].bool();valid=r['gt']['valid']
            iou=((pm&truth)&valid).flatten(1).sum(-1)/((pm|truth)&valid).flatten(1).sum(-1).clamp_min(1)
            reliable[qi]=(iou>=.5)&(f['class_logits'][0,0,qi].argmax(-1)==r['labels'][qi])
        kept=f['local_prediction']['kept'];label=label[kept];reliable=reliable[kept]
        rows.append(dict(gt=label.cpu(),reliable=reliable.cpu(),seen=set(instance[t][(semantic[t]>=2)&(semantic[t]<20)&(instance[t]>0)].cpu().tolist())))
    return rows

def measure(rows,predictions,slots):
    """Two-context diagnostics; all ratios are formed from explicit counts later."""
    assert len(rows)==len(predictions)==2
    first,now=rows;p0,p1=predictions
    history={}
    for word,gt,ok in zip(p0['ids'].tolist(),first['gt'].tolist(),first['reliable'].tolist()):history.setdefault(word,set()).add(gt if ok else -1)
    pure={w:next(iter(gs)) for w,gs in history.items() if len(gs)==1 and next(iter(gs))>0}
    result=dict(kept_current=len(now['gt']),reliable_current=int(now['reliable'].sum()),unknown_current=int((~now['reliable']).sum()),
        history_slots=len(history),pure_history_slots=len(pure),polluted_history_slots=len(history)-len(pure),
        existing_count=0,existing_correct=0,ranking_count=0,ranking_top1=0,gate_true_new=0,gate_pred_new=0,gate_new_tp=0,
        gate_known_count=0,false_new_seen=0,false_new_with_candidate=0,missing_reliable_history=0,false_merge=0,
        conflict_groups=0,conflict_losers=0,conflict_same_gt=0,conflict_different_gt=0,conflict_unknown=0,
        correct_existing_gate_rejected=0,incorrect_existing_proposal=0,final_new=0,
        geometry_query_count=0,geometry_available_queries=0,geometry_candidate_pairs=0,geometry_available_pairs=0,geometry_contradiction_sum=0.)
    geo=p1.get('geometry')
    if geo is not None:
        result.update(geometry_query_count=len(geo),geometry_available_queries=int((geo[...,0].amax(-1)>0).sum()) if geo.shape[1] else 0,
            geometry_candidate_pairs=geo.shape[0]*geo.shape[1],geometry_available_pairs=int((geo[...,0]>0).sum()),geometry_contradiction_sum=float(geo[...,-1].sum()))
    words=p1['words'];prob=p1['old_prob'];gate=p1['p_new']>p1['gate_threshold']
    proposals=words[prob.argmax(-1)] if len(words) else torch.full_like(p1['ids'],-1)
    groups={}
    for q in range(len(now['gt'])):
        if len(words) and not gate[q]:groups.setdefault(int(proposals[q]),[]).append(q)
    for word,qs in groups.items():
        if len(qs)<2:continue
        result['conflict_groups']+=1
        # Use exact production score/tie order.
        score=(1-p1['p_new'][qs])*prob[qs].max(-1).values;winner=qs[int(score.argmax())]
        for q in qs:
            if q==winner:continue
            result['conflict_losers']+=1
            if not (now['reliable'][q] and now['reliable'][winner]):result['conflict_unknown']+=1
            elif now['gt'][q]==now['gt'][winner]:result['conflict_same_gt']+=1
            else:result['conflict_different_gt']+=1
    for q,(g,ok) in enumerate(zip(now['gt'].tolist(),now['reliable'].tolist())):
        if not ok:continue
        old_seen=g in first['seen'];candidate=[w for w,gg in pure.items() if gg==g]
        isnew=not old_seen;prednew=bool(gate[q]) if len(words) else True
        result['gate_known_count']+=1;result['gate_true_new']+=int(isnew);result['gate_pred_new']+=int(prednew);result['gate_new_tp']+=int(isnew and prednew)
        finalword=int(p1['ids'][q]);born=finalword not in history;result['final_new']+=int(born)
        result['false_new_seen']+=int(old_seen and born)
        if old_seen and not candidate:result['missing_reliable_history']+=1
        if candidate:
            result['existing_count']+=1;result['ranking_count']+=1
            right=int(proposals[q]) in candidate
            result['ranking_top1']+=int(right);result['existing_correct']+=int(finalword in candidate)
            result['false_new_with_candidate']+=int(born)
            result['correct_existing_gate_rejected']+=int(right and prednew)
            result['incorrect_existing_proposal']+=int(not right)
        if finalword in pure and pure[finalword]!=g:result['false_merge']+=1
    gt_to_words={};word_to_gts={}
    for frame,pred in zip(rows,predictions):
        for gt,ok,word in zip(frame['gt'].tolist(),frame['reliable'].tolist(),pred['ids'].tolist()):
            if ok:
                gt_to_words.setdefault(gt,set()).add(word);word_to_gts.setdefault(word,set()).add(gt)
    result.update(fragmented_gt_objects=sum(len(ws)>1 for ws in gt_to_words.values()),
        merged_pred_ids=sum(len(gs)>1 for gs in word_to_gts.values()),reliable_gt_objects=len(gt_to_words),reliable_pred_ids=len(word_to_gts))
    return result

def summarize_counts(rows):
    sums={k:sum(r[k] for r in rows) for k in rows[0]} if rows else {}
    def ratio(a,b):return sums[a]/sums[b] if sums.get(b,0) else None
    return dict(counts=sums,ratios=dict(existing_ID_accuracy=ratio('existing_correct','existing_count'),
        existing_top1=ratio('ranking_top1','ranking_count'),NEW_precision=ratio('gate_new_tp','gate_pred_new'),NEW_recall=ratio('gate_new_tp','gate_true_new')))
