"""Supervision-only TALA. Nothing here is imported or consulted by model.step."""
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
        previous_active=out['previous_objects'].active_mask[0]
        history={s:i for s,i in self.bindings.items() if bool(previous_active[s])}
        represented=set(history.values());newborn=visible-represented
        # Historical queries never participate in the solver. Rejected proposals
        # remain in this prediction set and can receive a positive assignment.
        with torch.no_grad():
            _,assignment,_=understanding_loss(pred,render,truth,[t],torch.tensor(sorted(newborn),device=device),
                pixel_chunk=c.understanding_pixel_chunk,query_chunk=c.understanding_query_chunk,
                checkpoint_loss=False,baseline=c.baseline_understanding_loss)
        logits=p['birth_logits'][0].float();target=torch.zeros_like(logits)
        if assignment:target[list(assignment)]=1
        birth=F.binary_cross_entropy_with_logits(logits,target) if logits.numel() else logits.sum()*0
        # Objectness is distinct from novelty: a proposal on an existing object
        # can be an objectness positive and a novelty/birth negative.
        support={};dtarget=torch.full_like(logits,-1.)
        for q,source in enumerate(pred['mask_indices']):
            mask=out['source_masks'][source].bool();valid=mask&(sem<20)
            if int(valid.sum())<c.bootstrap_min_pixels:continue
            things=valid&(sem>=2)&(inst>0)
            if things.any():
                ids,counts=torch.unique(inst[things],return_counts=True);j=counts.argmax();iid=int(ids[j])
                if float(counts[j]/valid.sum())>=c.bootstrap_purity:
                    support[q]=iid;dtarget[q]=1
            elif float(((sem<2)&valid).sum()/valid.sum())>=c.bootstrap_purity:dtarget[q]=0
        valid=dtarget>=0;dl=p['detection_logits'][0].float()
        detection=F.binary_cross_entropy_with_logits(dl[valid],dtarget[valid]) if valid.any() else dl.sum()*0
        visibility=p['visibility_logits'][0].float();slots=p['history_slots']
        supervised=[i for i,s in enumerate(slots.tolist()) if s in history]
        vl=visibility.sum()*0
        if supervised:
            vt=visibility.new_tensor([float(history[int(slots[i])] in visible) for i in supervised])
            vl=F.binary_cross_entropy_with_logits(visibility[supervised],vt)
        admitted=p['admitted_proposals'].tolist();newslots=p['admitted_slots'].tolist()
        # Only accepted AND assigned queries can establish supervision bindings.
        # The bindings never enter model State or influence future acceptance.
        for q,s in zip(admitted,newslots):
            if q in assignment:
                iid=assignment[q]
                assert s not in self.bindings,'Persistent slot identity cannot be overwritten'
                self.bindings[s]=iid
                pixels=(inst==iid)&(sem>=2)&(sem<20)
                self.categories[s]=int(torch.mode(sem[pixels]).values)-2
        duplicate=0;claimed=set(represented)
        for q in admitted:
            if q in support:
                if support[q] in claimed:duplicate+=1
                claimed.add(support[q])
        # Metrics require actual SAM-supported identity, not just the existence
        # of a forced one-to-one assignment in an untrained network.
        proposals=set(int(q) for q in (logits.sigmoid()>=c.birth_threshold).nonzero().flatten())
        discovered={support[q] for q in proposals if q in support and support[q] in newborn}
        born={support[q] for q in admitted if q in support and support[q] in newborn}
        consistent=0;identity_checks=0
        if memory_render is not None:
            with torch.no_grad():
                for slot,iid in history.items():
                    if iid not in visible:continue
                    identity_checks+=1
                    mask=memory_render['region_mass'][0,0,slot]>.5
                    observed=mask&(sem>=2)&(sem<20)&(inst>0)
                    if observed.any():
                        dominant=int(torch.mode(inst[observed]).values)
                        consistent+=int(dominant==iid)
        inherited=int(previous_active.sum());active=int(out['full']['active_mask'].sum())
        metrics=dict(instance_identity_correct=consistent,instance_identity_total=identity_checks,discovery_tp=len(discovered),discovery_pred=len(proposals),discovery_gt=len(newborn),
            birth_tp=len(born),birth_pred=len(admitted),birth_gt=len(newborn),duplicate_births=duplicate,
            active_query_count=active,new_query_count=len(admitted),inherited_query_count=inherited,
            unbound_history_count=inherited-len(history),slot_overflow=p['overflow'],
            rediscoverable_gt=len((visible&self.seen)-represented),
            bound_history_count=len(history),proposal_supervised_positive=len(assignment),
            rejected_positive_count=sum(q not in admitted for q in assignment),
            visibility_gate_mean=float(p['visibility_gate'].detach().mean()) if inherited else 0.,
            history_update_norm=float(p['history_update_norm'].detach().mean()) if inherited else 0.,
            history_update_max=float(p['history_update_norm'].detach().max()) if inherited else 0.,
            inherited_id_consistent=int((out['full']['object_ids'][0,previous_active]==out['previous_objects'].object_ids[0,previous_active]).sum()),
            inherited_id_checks=inherited,birth_loss=float(birth.detach()),
            detection_loss=float(detection.detach()),visibility_loss=float(vl.detach()))
        for name in ('discovery','birth'):
            metrics[name+'_precision']=metrics[name+'_tp']/max(1,metrics[name+'_pred'])
            metrics[name+'_recall']=metrics[name+'_tp']/max(1,metrics[name+'_gt'])
        self.seen.update(visible)
        objective=c.proposal_birth_weight*birth+c.detection_weight*detection+c.visibility_weight*vl
        return objective,metrics,assignment,dict(self.bindings),dict(self.categories)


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
