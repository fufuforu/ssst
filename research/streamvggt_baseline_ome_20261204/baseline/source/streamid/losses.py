"""Frame-local Hungarian supervision and separately identified teacher-forced scene masks."""
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from .rendering import global_channels


def gt_objects(semantic,instance):
    valid=(semantic>=0)&(semantic<20)&((semantic<2)|(instance>0))
    masks=[];classes=[];ids=[]
    for cls in (0,1):
        mask=(semantic==cls)&valid
        if mask.any(): masks.append(mask);classes.append(cls);ids.append(0)
    for iid in torch.unique(instance[valid&(semantic>=2)&(instance>0)]).tolist():
        mask=(instance==iid)&valid&(semantic>=2)
        labels=semantic[mask].unique()
        if len(labels)!=1: raise ValueError(f'Scene instance {iid} has inconsistent semantic classes')
        masks.append(mask);classes.append(int(labels[0]));ids.append(iid)
    device=semantic.device
    return dict(masks=torch.stack(masks).float() if masks else semantic.new_empty((0,*semantic.shape)).float(),
        classes=torch.tensor(classes,device=device,dtype=torch.long),
        ids=torch.tensor(ids,device=device,dtype=torch.long),valid=valid)


def frame_loss(class_logits,masks,semantic,instance,c,query_valid=None):
    gt=gt_objects(semantic,instance)
    q=class_logits.shape[0];device=class_logits.device
    valid=gt['valid'].flatten()
    pred=masks[:q].flatten(1)[:,valid].float().clamp(1e-6,1-1e-6)
    target=gt['masks'].flatten(1)[:,valid]
    rows=cols=torch.empty(0,dtype=torch.long,device=device)
    if query_valid is None:query_valid=torch.ones(q,device=device,dtype=torch.bool)
    active=query_valid.nonzero().flatten()
    if len(target)>len(active): raise ValueError('Visible GT objects exceed object_queries; refusing silent truncation')
    if len(target) and valid.any():
        with torch.no_grad():
            bce=-torch.log1p(-pred).mean(-1,keepdim=True)-(pred.log()-torch.log1p(-pred))@target.T/pred.shape[1]
            dice=1-(2*pred@target.T+1)/(pred.sum(-1,keepdim=True)+target.sum(-1)[None]+1)
            cost=-c.class_cost*class_logits.softmax(-1)[:,gt['classes']]+c.bce_cost*bce+c.dice_cost*dice
            a,b=linear_sum_assignment(cost[active].cpu().numpy());a=active[torch.as_tensor(a,device=device)].cpu().numpy()
            rows=torch.as_tensor(a,device=device);cols=torch.as_tensor(b,device=device)
    labels=torch.full((q,),20,device=device,dtype=torch.long);labels[rows]=gt['classes'][cols]
    weights=class_logits.new_ones(21);weights[-1]=c.no_object_weight
    if valid.any(): classification=F.cross_entropy(class_logits[query_valid],labels[query_valid],weight=weights)
    else: classification=class_logits.sum()*0  # all-ignore images supply no negative labels
    bce=dice=class_logits.sum()*0
    if len(rows):
        paired=target[cols];matched=pred[rows]
        with torch.autocast(matched.device.type,enabled=False):
            bce=F.binary_cross_entropy(matched.float(),paired.float())
        dice=(1-(2*(matched*paired).sum(-1)+1)/(matched.sum(-1)+paired.sum(-1)+1)).mean()
    matched_ids=torch.zeros(q,device=device,dtype=torch.long)
    matched_ids[rows]=gt['ids'][cols]
    thing=(matched_ids>0)&(labels>=2)&(labels<20)
    return dict(classification=classification,mask_bce=bce,mask_dice=dice,
        matched_ids=matched_ids,thing_valid=thing,labels=labels,rows=rows,cols=cols,gt=gt)


def understanding_loss(model,result,supervision,renderer,generator=None):
    """B=1 clip. Supplied render cameras must ALREADY be in the prediction gauge.

    Does not estimate a similarity from target RGB/depth or future features.
    Camera-gauge policy is deliberately a caller contract, never a hidden aligner.
    """
    if result['tokens'].shape[0]!=1: raise ValueError('One independent scene per call')
    c=model.c;t_count=result['tokens'].shape[1]
    rows=[];renders=[]
    for t in range(t_count):
        local_gs=result['gaussians'][:,t]
        if c.isolate_understanding: local_gs=local_gs.detach()
        render=renderer(local_gs,result['gaussian_membership'][:,t],
            supervision['c2w'][t:t+1][None],supervision['k'][t:t+1][None])
        renders.append(render)
        rows.append(frame_loss(result['class_logits'][0,t],render['masks'][0,0],
            supervision['semantic'][t],supervision['instance'][t],c,result['query_valid'][0,t]))
    matched=torch.stack([row['matched_ids'] for row in rows]);valid=torch.stack([row['thing_valid'] for row in rows])
    identity=model.identity.training_clip(result['object_tokens'][0],matched,valid,generator)
    terms={name:torch.stack([row[name] for row in rows]).mean() for name in ('classification','mask_bce','mask_dice')}
    terms['id_prediction']=identity['loss']
    terms['total']=c.lambda_cls*terms['classification']+c.lambda_mask*(c.mask_bce_weight*terms['mask_bce']+
        c.mask_dice_weight*terms['mask_dice'])+c.lambda_id*terms['id_prediction']
    return terms,dict(matches=rows,id=identity,renders=renders)


def teacher_forced_scene(result,diagnostic,slots):
    """Clearly diagnostic/teacher-forced channels; never used by Model.step()."""
    features=[]
    for t,row in enumerate(diagnostic['matches']):
        selected=torch.zeros_like(row['labels'],dtype=torch.bool);selected[row['rows']]=True
        ids=diagnostic['id']['memory_ids'][t]
        features.append(global_channels(result['gaussian_membership'][0,t],row['labels'],ids,slots,selected))
    return result['gaussians'].flatten(1,2),torch.cat(features,0)[None]
