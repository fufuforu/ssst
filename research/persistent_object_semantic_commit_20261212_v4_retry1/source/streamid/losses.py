"""A2 source-supported many-to-one loss and per-positive-query MOTIP loss."""
import torch
from torch.nn import functional as F
from .rendering import global_channels


def gt_objects(semantic,instance):
    valid=(semantic>=0)&(semantic<20)&((semantic<2)|(instance>0))
    masks=[(semantic==cls)&valid for cls in (0,1)];classes=[0,1];ids=[0,0]
    for iid in torch.unique(instance[valid&(semantic>=2)&(instance>0)]).tolist():
        mask=(instance==iid)&valid&(semantic>=2);labels=semantic[mask].unique()
        if len(labels)!=1:raise ValueError('Inconsistent GT instance class')
        masks.append(mask);classes.append(int(labels[0]));ids.append(iid)
    return dict(masks=torch.stack(masks).float(),classes=torch.tensor(classes,device=semantic.device),
        ids=torch.tensor(ids,device=semantic.device),valid=valid)


def frame_loss(class_logits,masks,semantic,instance,c,query_valid=None,support=None):
    # BCE must run outside CUDA autocast, including the separate Stuff term.
    with torch.autocast(class_logits.device.type,enabled=False):
        return _frame_loss(class_logits.float(),masks.float(),semantic,instance,c,query_valid,support)


def _frame_loss(class_logits,masks,semantic,instance,c,query_valid=None,support=None):
    if support is None:raise ValueError('A2 many-to-one requires true SAM source support, no Hungarian fallback')
    gt=gt_objects(semantic,instance);q=len(class_logits);device=class_logits.device
    if masks.shape[0]!=q:raise ValueError('Independent Q mask channels required')
    if query_valid is None:query_valid=torch.ones(q,device=device,dtype=torch.bool)
    ns=support['num_superpoints'];stuff=support['stuff_indices']
    thing_query=query_valid.clone();thing_query[list(stuff)]=False
    with torch.no_grad():
        source=support['source_indices'];sp=support['source_superpoint_ids']
        sem=semantic.flatten()[source];inst=instance.flatten()[source]
        valid=(sem>=0)&(sem<20)&((sem<2)|(inst>0))
        counts=torch.bincount(sp[valid],minlength=ns).clamp_min(1)
        scores=masks.new_zeros(ns,len(gt['ids'])-2)
        for col,iid in enumerate(gt['ids'][2:]):
            hit=valid&(sem>=2)&(inst==iid)
            scores[:,col]=torch.bincount(sp[hit],minlength=ns).float()/counts
        allowed=(scores>0)&(scores>=c.support_purity)
        qi=allowed.any(1).nonzero().flatten()
        ki=scores.masked_fill(~allowed,-1)[qi].argmax(1)+2 if len(qi) else qi
        if 'query_indices' in support:
            indices=support['query_indices'];assert len(indices)==ns and indices.unique().numel()==ns
            qi=indices[qi]
    labels=torch.full((q,),20,device=device,dtype=torch.long);labels[qi]=gt['classes'][ki]
    labels[stuff[0]]=0;labels[stuff[1]]=1
    ids=torch.zeros(q,device=device,dtype=torch.long);ids[qi]=gt['ids'][ki]
    # Unmatched superpoint queries are no-object negatives. Fixed Stuff seeds
    # are supervised separately, like A2. All A2 superpoints seed queries.
    negative=thing_query.clone();negative[qi]=False
    zero=masks.sum()*0+class_logits.sum()*0
    def instance_mean(x):
        unique,inverse=torch.unique(ki,sorted=True,return_inverse=True)
        sums=x.new_zeros(len(unique)).index_add(0,inverse,x)
        return (sums/torch.bincount(inverse,minlength=len(unique)).to(x.dtype)).mean()
    classification=tb=td=sb=sd=zero
    if bool(gt['valid'].any()):
        # Exactly A2's 19-way Thing/noobj CE, positive GT-group mean and
        # negative-query mean computed independently.
        per=F.cross_entropy(class_logits[:,2:].float(),(labels-2).clamp_min(0),reduction='none')
        groups=len(ki.unique());denom=groups+(.1 if bool(negative.any()) else 0.)
        positive=instance_mean(per[qi])*groups if len(qi) else zero
        background=.1*per[negative].mean() if bool(negative.any()) else zero
        classification=(positive+background)/max(denom,1e-6)
        flat=masks.flatten(1)[:,gt['valid'].flatten()].float().clamp(1e-6,1-1e-6)
        targets=gt['masks'].flatten(1)[:,gt['valid'].flatten()]
        if len(qi):
            p,y=flat[qi],targets[ki]
            tb=instance_mean(F.binary_cross_entropy(p,y,reduction='none').mean(-1))
            td=instance_mean(1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1))
        p,y=flat[list(stuff)],targets[:2]
        sb=F.binary_cross_entropy(p,y)
        sd=(1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1)).mean()
    rows=torch.cat((qi,torch.tensor(stuff,device=device)));cols=torch.cat((ki,torch.arange(2,device=device)))
    return dict(classification=classification,mask_bce=tb+sb,mask_dice=td+sd,
        thing_bce=tb,thing_dice=td,stuff_bce=sb,stuff_dice=sd,
        matched_ids=ids,thing_valid=ids>0,labels=labels,rows=rows,cols=cols,gt=gt,
        positive_queries=qi,positive_gt_columns=ki,unsupported_GT_count=int((~allowed.any(0)).sum()),thing_query=thing_query)


def understanding_loss(model,result,supervision,renderer,generator=None):
    c=model.c;rows=[];renders=[];observation_rows=[];observation_features=[];production_id_losses=[]
    emitted_features={}
    persistent=any('supervision_mode' in x for x in result['query_support'])
    if persistent:
        from .persistent_supervision import SupervisionLedger,supervised_frame
        ledger=SupervisionLedger()
    for t in range(result['tokens'].shape[1]):
        render=renderer(result['gaussians'][:,t],result['gaussian_membership'][:,t],
            supervision['c2w'][t:t+1][None],supervision['k'][t:t+1][None],detach_geometry_for_masks=c.isolate_understanding)
        renders.append(render)
        support=result['query_support'][t]
        if not persistent:
            rows.append(frame_loss(result['class_logits'][0,t],render['masks'][0,0],supervision['semantic'][t],supervision['instance'][t],c,result['query_valid'][0,t],support))
        else:
            with torch.autocast(result['class_logits'].device.type,enabled=False):
                rows.append(supervised_frame(result['class_logits'][0,t].float(),render['masks'][0,0].float(),supervision['semantic'][t],supervision['instance'][t],c,result['query_valid'][0,t],support,ledger))
            # Supervise the actual observation -> predicted persistent history
            # association with loss-only ledger labels. Unknown/polluted states
            # remain in the competing vocabulary; GT never selects routing.
            raw=rows[-1]['observation_targets']['matched_ids'][list(support['observation_indices'])]
            words=torch.tensor(support['persistent_ids'],device=raw.device,dtype=torch.long)
            # Runtime memory is detached. For the loss only, reconnect each
            # predicted word to the identical state token emitted earlier in
            # this clip. This credits the updater for association without
            # changing history values, GT routing, or the production ID head.
            history=support['history_queries']
            if len(words):
                linked=[]
                for index,word in enumerate(words.tolist()):
                    live=emitted_features.get(word)
                    if live is None:linked.append(history[index])
                    else:
                        if not torch.equal(live.detach().float(),history[index].float()):
                            raise RuntimeError('Loss history must exactly match emitted predicted state')
                        linked.append(live.float())
                history=torch.stack(linked)
            assoc=model.identity.associate(support['observation_tokens'],history,words)
            targets=torch.full_like(raw,c.id_slots)
            bindings=rows[-1]['ledger']
            for g in raw[raw>0].unique().tolist():
                candidates=sorted(w for w in support['persistent_ids'] if bindings.get(w)==g)
                if candidates:targets[raw==g]=candidates[0]
            positive=raw>0
            if positive.any():
                production_id_losses.append(torch.nn.functional.nll_loss(assoc['log_probs'][positive],targets[positive]))
            if support['supervision_mode'].endswith('b'):
                d=support['num_superpoints'];stuff=support['stuff_indices']
                obs_features=torch.cat((support['observation_tokens'],result['object_tokens'][0,t,list(stuff)]))
                obs_classes=torch.cat((support['observation_class_logits'],result['class_logits'][0,t,list(stuff)]))
                obs_mass=torch.cat((support['observation_membership'],result['token_membership'][0,t,:,list(stuff)]),-1)
                obs_render=renderer(result['gaussians'][:,t],obs_mass.repeat_interleave(c.children,dim=0)[None],supervision['c2w'][t:t+1][None],supervision['k'][t:t+1][None],detach_geometry_for_masks=True)
                obs_support=dict(support,stuff_indices=(d,d+1),query_indices=torch.arange(d,device=obs_classes.device))
                observation_rows.append(frame_loss(obs_classes,obs_render['masks'][0,0],supervision['semantic'][t],supervision['instance'][t],c,None,obs_support))
                observation_features.append(obs_features)
            for query,word in support.get('committed_query_ids',{}).items():
                emitted_features[int(word)]=result['object_tokens'][0,t,int(query)]
    matched=torch.stack([r['matched_ids'] for r in rows]);valid=torch.stack([r['thing_valid'] for r in rows])
    identity=model.identity.training_clip(result['object_tokens'][0],matched,valid,generator)
    terms={name:torch.stack([r[name] for r in rows]).mean() for name in ['classification','mask_bce','mask_dice','thing_bce','thing_dice','stuff_bce','stuff_dice']}
    if observation_rows:
        from torch.nn import functional as F
        maxq=max(len(x) for x in observation_features)
        features=torch.stack([F.pad(x,(0,0,0,maxq-len(x))) for x in observation_features])
        oid=torch.stack([F.pad(r['matched_ids'],(0,maxq-len(r['matched_ids']))) for r in observation_rows])
        oval=oid>0
        observation_identity=model.identity.training_clip(features,oid,oval,generator)
        for name in terms:terms[name]=.5*(terms[name]+torch.stack([r[name] for r in observation_rows]).mean())
        identity_loss=.5*(identity['loss']+observation_identity['loss'])
    else:identity_loss=identity['loss']
    if production_id_losses:identity_loss=.5*(identity_loss+torch.stack(production_id_losses).mean())
    terms['id_prediction']=identity_loss
    if persistent:
        terms['production_id_prediction']=torch.stack(production_id_losses).mean() if production_id_losses else result['object_tokens'].sum()*0
    terms['total']=c.lambda_cls*terms['classification']+c.lambda_mask*(c.mask_bce_weight*terms['mask_bce']+c.mask_dice_weight*terms['mask_dice'])+c.lambda_id*terms['id_prediction']
    return terms,dict(matches=rows,id=identity,renders=renders)


def teacher_forced_scene(result,diagnostic,slots,upto=None):
    if upto is None:upto=len(diagnostic['matches'])
    features=[]
    for t,row in enumerate(diagnostic['matches'][:upto]):
        selected=torch.zeros_like(row['labels'],dtype=torch.bool);selected[row['rows']]=True
        features.append(global_channels(result['gaussian_membership'][0,t],row['labels'],diagnostic['id']['memory_ids'][t],slots,selected))
    return result['gaussians'][:,:upto].flatten(1,2),torch.cat(features,0)[None]
