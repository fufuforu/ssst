"""Dynamic per-rank scenes, explicit bucketed gradient average, sharded AdamW."""
import math
import torch
import torch.distributed as dist


def parameter_groups(model,c):
    decay=[];no_decay=[];description=[]
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        group=decay if p.ndim>=2 and not name.endswith('bias') else no_decay
        group.append(p);description.append(dict(name=name,shape=list(p.shape),weight_decay=c.weight_decay if group is decay else 0.))
    return [dict(params=decay,weight_decay=c.weight_decay),dict(params=no_decay,weight_decay=0.)],description


def learning_rate(update,total,c):
    warmup=max(1,round(total*c.warmup_fraction))
    if update<warmup:return c.learning_rate*(update+1)/warmup
    progress=min(1.,(update-warmup)/max(1,total-warmup))
    return c.learning_rate*(c.lr_floor+(1-c.lr_floor)*.5*(1+math.cos(math.pi*progress)))


def average_gradients(parameters,world,bucket_elements=4*1024*1024):
    """Different dynamic graphs/unused slots are legal; all ranks use same order.

    A missing local gradient contributes zero; global presence is reduced first
    so globally unused parameters retain grad=None (AdamW must not decay them).
    """
    if world==1:return
    presence=torch.tensor([p.grad is not None for p in parameters],device=parameters[0].device,dtype=torch.int32)
    dist.all_reduce(presence,op=dist.ReduceOp.MAX)
    active=[p for p,yes in zip(parameters,presence.cpu().tolist()) if yes]
    group=[];count=0
    def reduce(bucket):
        value=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in bucket])
        dist.all_reduce(value);value/=world
        offset=0
        for p in bucket:
            gradient=value[offset:offset+p.numel()].reshape_as(p)
            if p.grad is None:p.grad=gradient.clone()
            else:p.grad.copy_(gradient)
            offset+=p.numel()
    for p in active:
        if group and count+p.numel()>bucket_elements:
            reduce(group);group=[];count=0
        group.append(p);count+=p.numel()
    if group:reduce(group)


def aggregate_scalars(accumulator,device,world):
    local={key:(sum(values),len(values)) for key,values in accumulator.items()}
    keys=sorted(local)
    if world>1:
        gathered=[None]*world;dist.all_gather_object(gathered,keys)
        keys=sorted(set(key for rankkeys in gathered for key in rankkeys))
    values=torch.tensor([local.get(k,(0.,0.)) for k in keys],device=device,dtype=torch.float64)
    if world>1:dist.all_reduce(values)
    rows=values.cpu().tolist()
    result={key:total/count for key,(total,count) in zip(keys,rows) if count}
    for stage in range(1,5):
        prefix=f'object/step{stage}/'
        for name,num,den in [('matching_accuracy','matching_correct','matching_total'),('matching_precision','match_tp','match_pred'),
                             ('matching_recall','match_tp','match_gt'),('birth_precision','birth_tp','birth_pred'),('birth_recall','birth_tp','birth_gt')]:
            if result.get(prefix+den,0)>0:result[prefix+name]=result[prefix+num]/result[prefix+den]
    for name,num,den in [('matching_accuracy','matching_correct','matching_total'),('matching_precision','match_tp','match_pred'),
                         ('matching_recall','match_tp','match_gt'),('birth_precision','birth_tp','birth_pred'),('birth_recall','birth_tp','birth_gt')]:
        numerator=sum(result.get(f'object/step{t}/{num}',0) for t in range(1,5))
        denominator=sum(result.get(f'object/step{t}/{den}',0) for t in range(1,5))
        if denominator>0:result['object/'+name]=numerator/denominator
    for name in ('active_query_count','new_query_count','matched_query_count','invalid_query_count','missing_history_object_count'):
        key='object/step4/'+name
        if key in result:result['object/'+name]=result[key]
    return result


def family_gradient_norms(model,families):
    """Keep every diagnostic, with a single host transfer for all families.

    Per-parameter squared norms remain FP32, as in the original diagnostic;
    accumulation uses FP64 to match the previous Python float summation.
    This function never changes parameter gradients or optimizer state.
    """
    device=next(model.parameters()).device
    totals=[]
    for family in families:
        values=[p.grad.detach().float().square().sum().double()
                for p in model.get_submodule(family).parameters() if p.grad is not None]
        totals.append(torch.stack(values).sum() if values else torch.zeros((),device=device,dtype=torch.float64))
    return dict(zip(families,torch.stack(totals).sqrt().cpu().tolist()))
