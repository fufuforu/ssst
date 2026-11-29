"""Fixed-slot TALA. All slots propagate independently of this GT-only ledger."""
import torch
from torch.nn import functional as F
from .memory_losses import understanding_loss


class TrackletCriterion:
    def __init__(self,c):
        self.c=c;self.bindings={};self.categories={};self.seen=set()

    def step(self,out,render,truth,t,memory_render=None):
        c=self.c;p=out['propagation'];pred=out['solo'];device=pred['class_logits'].device
        sem=truth['semantic'][t];inst=truth['instance'][t]
        visible=set(int(i) for i in torch.unique(inst[(sem>=2)&(sem<20)&(inst>0)]))
        history=dict(self.bindings);newborn=visible-set(history.values())
        free=[q for q in range(c.max_objects) if q not in history]
        assignment={}
        if free and newborn:
            slots=torch.tensor(free,device=device)
            reduced=dict(pred,class_logits=pred['class_logits'][:,slots],p_class=pred['p_class'][:,slots],active_mask=pred['active_mask'][:,slots])
            reduced_render=dict(render,region_mass=torch.cat((render['region_mass'][:,:,slots],render['region_mass'][:,:,c.max_objects:c.max_objects+2]),2))
            with torch.no_grad():
                _,mapping,_=understanding_loss(reduced,reduced_render,truth,[t],torch.tensor(sorted(visible),device=device),
                    target_ids=newborn,pixel_chunk=c.understanding_pixel_chunk,query_chunk=c.understanding_query_chunk,
                    checkpoint_loss=False,baseline=c.baseline_understanding_loss)
            assignment={free[q]:iid for q,iid in mapping.items()}
            for q,iid in assignment.items():
                self.bindings[q]=iid
                pixels=(inst==iid)&(sem>=2)&(sem<20)
                self.categories[q]=int(torch.mode(sem[pixels]).values)-2
        visibility=p['visibility_logits'][0].float();vl=visibility.sum()*0
        if history:
            slots=list(history);target=visibility.new_tensor([float(history[q] in visible) for q in slots])
            vl=F.binary_cross_entropy_with_logits(visibility[slots],target)
        predicted=(p['occupied'][0]&~p['occupied_before'][0]).nonzero().flatten().tolist()
        support={}
        with torch.no_grad():
            for q in predicted:
                pixels=(render['region_mass'][0,0,q]>.5)&(sem>=2)&(sem<20)&(inst>0)
                if pixels.any():
                    ids,counts=torch.unique(inst[pixels],return_counts=True);j=counts.argmax()
                    if float(counts[j]/pixels.sum())>=c.bootstrap_purity:support[q]=int(ids[j])
        discovered={iid for iid in support.values() if iid in newborn}
        claimed=set(history.values());duplicate=0
        for q in predicted:
            if q in support:
                duplicate+=int(support[q] in claimed);claimed.add(support[q])
        consistent=0;identity_checks=0
        if memory_render is not None:
            with torch.no_grad():
                for q,iid in history.items():
                    if iid not in visible:continue
                    identity_checks+=1
                    pixels=(memory_render['region_mass'][0,0,q]>.5)&(sem>=2)&(sem<20)&(inst>0)
                    if pixels.any():consistent+=int(int(torch.mode(inst[pixels]).values)==iid)
        inherited=c.max_objects if t else 0
        metrics=dict(active_query_count=c.max_objects,fixed_query_count=c.max_objects,
            inherited_query_count=inherited,new_query_count=0,bound_query_count=len(self.bindings),free_query_count=c.max_objects-len(self.bindings),
            new_bound_query_count=len(assignment),unrepresented_gt_overflow=len(newborn)-len(assignment),
            discovery_tp=len(discovered),discovery_pred=len(predicted),discovery_gt=len(newborn),
            birth_tp=len(discovered),birth_pred=len(predicted),birth_gt=len(newborn),duplicate_births=duplicate,
            rediscoverable_gt=len((visible&self.seen)-set(history.values())),
            instance_identity_correct=consistent,instance_identity_total=identity_checks,
            inherited_id_consistent=int((out['full']['object_ids']==out['previous_objects'].object_ids).sum()) if t else 0,
            inherited_id_checks=inherited,history_update_norm=float(p['history_update_norm'].detach().mean()) if t else 0.,
            history_update_max=float(p['history_update_norm'].detach().max()) if t else 0.,
            visibility_gate_mean=float(p['visibility_gate'].detach().mean()) if t else 0.,visibility_loss=float(vl.detach()))
        for name in ('discovery','birth'):
            metrics[name+'_precision']=metrics[name+'_tp']/max(1,metrics[name+'_pred'])
            metrics[name+'_recall']=metrics[name+'_tp']/max(1,metrics[name+'_gt'])
        self.seen.update(visible)
        return c.visibility_weight*vl,metrics,assignment,dict(self.bindings),dict(self.categories)


def aggregate_object_metrics(rows):
    """Pool counts; weight historical means by observed queries, maxima by max."""
    totals={}
    ratio_names={name+'_'+suffix for name in ('discovery','birth') for suffix in ('precision','recall')}
    weighted={'visibility_gate_mean','history_update_norm'}
    means={'birth_loss','detection_loss','visibility_loss'}
    for row in rows:
        for key,value in row.items():
            if key.startswith('_') or key in ratio_names:continue
            if key in weighted:value*=row['inherited_query_count']
            if key=='history_update_max':totals[key]=max(totals.get(key,0.),value)
            else:totals[key]=totals.get(key,0.)+value
    denominator=totals.get('inherited_query_count',0.)
    for key in weighted:
        if key in totals:totals[key]/=max(1.,denominator)
    for key in means:
        if key in totals:totals[key]/=max(1,len(rows))
    endpoints=[row['active_query_count'] for row in rows if row.get('_final_frame')]
    if endpoints:totals['active_query_count']=sum(endpoints)/len(endpoints)
    for name,num,den in [('discovery_precision','discovery_tp','discovery_pred'),('discovery_recall','discovery_tp','discovery_gt'),
            ('birth_precision','birth_tp','birth_pred'),('birth_recall','birth_tp','birth_gt'),
            ('identity_consistency','instance_identity_correct','instance_identity_total'),
            ('slot_identity_consistency','inherited_id_consistent','inherited_id_checks')]:
        totals[name]=totals.get(num,0.)/max(1.,totals.get(den,0.))
    return totals
