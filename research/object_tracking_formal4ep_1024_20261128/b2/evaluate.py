import json
from pathlib import Path
import numpy as np
import torch
from .metrics import Metrics
from .data import move_batch,scopes
from .losses import rgb_terms,understanding_loss,matching_loss


def scalar(writer,key,value,step):
    if value is not None and np.isfinite(value):writer.add_scalar(key,value,step)


def color(labels,instance=False):
    labels=labels.detach().cpu().long()
    channels=[(labels*31+71)%255,(labels*67+137)%255,(labels*131+29)%255] if instance else [(labels*37+53)%255,(labels*97+31)%255,(labels*173+71)%255]
    rgb=torch.stack(channels).float()/255
    if instance:rgb[:,labels==0]=0
    else:rgb[:,labels>=20]=0
    return rgb


def images(writer,model,out,batch,t,step,prefix):
    gt=batch['supervision'];camera=gt['c2w'][t:t+1][None];k=gt['intrinsics'][t:t+1][None]
    full=model.render(out['full'],camera,k)
    solo=model.render(out['solo'],camera,k)
    row=[gt['rgb'][t].cpu(),solo['images_pred'][0,0].cpu().clamp(0,1)]
    if out['history'] is not None:
        before=model.render(out['history'],camera,k);row.append(before['images_pred'][0,0].cpu().clamp(0,1))
    row.append(full['images_pred'][0,0].cpu().clamp(0,1))
    writer.add_images(f'{prefix}/step{t+1}/rgb_GT_solo_history_full',torch.stack(row),step)
    for name,truth,prediction,instance in [('semantic',gt['semantic'][t],full['semantic'][0,0],False),
                                         ('instance',gt['instance'][t],full['instance'][0,0],True),
                                         ('panoptic',gt['semantic'][t]*1000+gt['instance'][t],full['panoptic'][0,0],True)]:
        writer.add_images(f'{prefix}/step{t+1}/{name}_GT_prediction',torch.stack((color(truth,instance),color(prediction,instance))),step)
    depth=torch.stack((gt['depth_m'][t].cpu(),full['depths_pred'][0,0].cpu()/model.c.units_per_meter)).clamp(0,5)/5
    writer.add_images(f'{prefix}/step{t+1}/depth_GT_prediction_0to5m',depth,step)
    admission=gt['rgb'][t].cpu().clone()
    ids=out['candidate_source_indices'].cpu();selected=out['accepted'].cpu()
    h,w=admission.shape[-2:]
    admission[:,ids//w,ids%w]=torch.where(selected[None],torch.tensor([[0.],[1.],[0.]]),torch.tensor([[1.],[0.],[0.]]))
    writer.add_image(f'{prefix}/step{t+1}/candidate_token_admission_green_red',admission,step)
    if t and bool(gt['novel_eligible'][t-1]):
        i=4+t-1
        novel=model.render(out['full'],gt['c2w'][i:i+1][None],gt['intrinsics'][i:i+1][None])
        writer.add_images(f'{prefix}/step{t+1}/novel_GT_prediction',torch.stack((gt['rgb'][i].cpu(),novel['images_pred'][0,0].cpu().clamp(0,1))),step)


@torch.no_grad()
def evaluate(model,dataset,perceptual,writer,step,output,limit=0,prefix='val'):
    was=model.training;model.eval()
    trackers={};numbers={};object_counts={};switches=0
    count=min(len(dataset),limit or len(dataset))
    selected=np.linspace(0,len(dataset)-1,count).astype(int).tolist() if limit else range(len(dataset))
    try:
        for position,index in enumerate(selected):
            batch=move_batch(dataset[index],'cuda');gt=batch['supervision'];state=None
            from streaming_v1.metrics import IdentityMetrics
            identity_tracker=IdentityMetrics();previous_map={};seen=set()
            for t in range(4):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out,state=model.step(batch['inputs']['images'][t:t+1],batch['inputs']['intrinsics'][t:t+1],state,step)
                scope=scopes(t,gt['novel_eligible'])
                scope['context']=list(range(t+1))
                for name,ids in scope.items():
                    rendered=model.render(out['full'],gt['c2w'][ids][None],gt['intrinsics'][ids][None])
                    _,metric=rgb_terms(rendered,gt,ids,perceptual,model.c,model.c.lpips_weight)
                    key=f'step{t+1}/{name}'
                    numbers.setdefault(key,[]).append(metric)
                    tracker=trackers.setdefault(key,Metrics());tracker.add(out['full'],rendered,gt,ids)
                    if name=='current':current_render=rendered
                observed=torch.unique(gt['instance'][:t+1][(gt['semantic'][:t+1]>=2)&(gt['semantic'][:t+1]<20)&(gt['instance'][:t+1]>0)])
                _,full_map,_=understanding_loss(out['full'],current_render,gt,[t],observed)
                solo=model.render(out['solo'],gt['c2w'][t:t+1][None],gt['intrinsics'][t:t+1][None])
                _,solo_metrics=rgb_terms(solo,gt,[t],perceptual,model.c,model.c.lpips_weight)
                skey=f'step{t+1}/solo';numbers.setdefault(skey,[]).append(solo_metrics)
                trackers.setdefault(skey,Metrics()).add(out['solo'],solo,gt,[t])
                current_ids=torch.unique(gt['instance'][t][(gt['semantic'][t]>=2)&(gt['semantic'][t]<20)&(gt['instance'][t]>0)])
                from .bootstrap import proposal_labels
                labels=proposal_labels(out['source_masks'],out['solo']['mask_indices'],gt['semantic'][t],gt['instance'][t],model.c)
                candidate_map={q:v['instance_id'] for q,v in labels.items()}
                _,om=matching_loss(out,candidate_map,previous_map,seen,current_ids)
                for key,value in om.items():object_counts[key]=object_counts.get(key,0)+value
                identity_tracker.add(current_render['semantic'][0,0],current_render['instance'][0,0],gt['semantic'][t],gt['instance'][t])
                for query,iid in candidate_map.items():
                    slot=int(out['matching']['candidate_to_persistent'][query])
                    if slot>=0:previous_map[slot]=iid
                seen.update(int(i) for i in current_ids)
                if writer and position==0:images(writer,model,out,batch,t,step,prefix+'/visual')
                if writer and position==0:
                    for name in ('distance','normalized_distance','novelty','token_novelty'):
                        value=out['admission'].get(name)
                        if value is not None and value.numel():writer.add_histogram(f'{prefix}/admission/step{t+1}/{name}',value.cpu(),step)
                    writer.add_histogram(f'{prefix}/object/step{t+1}/association_confidence',out['solo']['membership'].detach().cpu(),step)
                del out
            switches+=identity_tracker.result()['ID_switches']
            del state,batch
        result={}
        for key,tracker in trackers.items():
            metrics=tracker.result();rows=numbers[key]
            metrics.update({k:float(np.mean([r[k] for r in rows if k in r])) for k in rows[0]})
            result[key]=metrics
            if writer:
                for name,value in metrics.items():scalar(writer,f'{prefix}/{key}/{name}',value,step)
                stage,scope=key.split('/')
                for source,target in [('psnr','recon'),('ssim','recon'),('lpips','recon'),('semantic_miou','semantic'),('instance_map','instance'),('panoptic_pq','panoptic')]:
                    if source in metrics:scalar(writer,f'{prefix}/{target}/{stage}_{scope}_{source}',metrics[source],step)
        for name,numerator,denominator in [('matching_accuracy','matching_correct','matching_total'),
                 ('matching_precision','match_tp','match_pred'),('matching_recall','match_tp','match_gt'),
                 ('birth_precision','birth_tp','birth_pred'),('birth_recall','birth_tp','birth_gt')]:
            if object_counts.get(denominator,0):
                object_counts[name]=object_counts[numerator]/object_counts[denominator]
        object_counts['id_switch_count']=switches
        if writer:
            for name,value in object_counts.items():scalar(writer,f'{prefix}/object/{name}',value,step)
            writer.flush()
        receipt=dict(status='PASSED',optimizer_step=step,windows=count,full_validation=not bool(limit),
                     metrics=result,objects=object_counts,
                     definitions='A2 candidate thresholds and assemble_panoptic; TorchMetrics COCO AP across all windows; confusion/PQ counts aggregate before class means')
        path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        return receipt
    finally:model.train(was)
