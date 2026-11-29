"""GT identity lives only in supervision; inference never receives this mapping."""
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from streaming_v1.losses import dice,supervised_contrastive
from .data import scopes


from .memory_losses import understanding_loss


def rgb_terms(render,truth,indices,perceptual,c,lpips_weight):
    # Original A2 SSIM implementation (11x11), not V1's 3x3 approximation.
    from native_scannet.core import ssim_loss
    rgb=render['images_pred'].clamp(0,1);target=truth['rgb'][indices][None]
    l1=F.l1_loss(rgb,target);ssim=ssim_loss(rgb.flatten(0,1),target.flatten(0,1))
    with torch.autocast(rgb.device.type,enabled=False):
        a=rgb.flatten(0,1).float()*2-1;b=target.flatten(0,1).float()*2-1
        if lpips_weight and torch.is_grad_enabled() and a.requires_grad:
            from torch.utils.checkpoint import checkpoint
            lp=checkpoint(lambda x,y:perceptual(x,y).mean(),a,b,use_reentrant=False)
        else:
            # Keep the diagnostic while avoiding a useless VGG graph during the
            # zero-weight LPIPS portion of the A2 schedule.
            with torch.no_grad():lp=perceptual(a,b).mean()
    prediction=render['depths_pred']/c.units_per_meter;depth=truth['depth_m'][indices][None]
    valid=(depth>0)&torch.isfinite(prediction)
    dl=F.l1_loss(prediction[valid],depth[valid]) if valid.any() else l1*0
    with torch.no_grad():
        mse=(rgb.float()-target.float()).square().flatten(2).mean(-1)
        metrics=dict(psnr=float((-10*mse.clamp_min(1e-12).log10()).mean()),ssim=float(1-2*ssim),lpips=float(lp),depth_loss=float(dl))
        if valid.any():
            metrics.update(depth_absrel=float(((prediction[valid]-depth[valid]).abs()/depth[valid]).mean()),
                           depth_rmse=float((prediction[valid]-depth[valid]).square().mean().sqrt()))
    return l1+.2*ssim+lpips_weight*lp+c.depth_weight*dl,metrics


def matching_loss(out,candidate_map,history_map,seen_before,truth_ids):
    matching=out['matching'];logits=matching['logits'][0];n=logits.shape[0]
    target=torch.full((n,),-100,device=logits.device,dtype=torch.long)
    current_gt={int(i) for i in truth_ids}
    active_history_gt={iid for query,iid in history_map.items() if out['previous_objects'].active_mask[0,query]}
    missing=len((current_gt&seen_before)-active_history_gt)
    new_gt=set();existing_gt=set()
    for query,iid in candidate_map.items():
        if iid in seen_before:
            previous=[q for q,v in history_map.items() if v==iid and out['previous_objects'].active_mask[0,q]]
            if previous:target[query]=previous[0];existing_gt.add(query)
            # Missing historical objects are ignored, never true-birth positives.
        else:target[query]=logits.shape[-1]-1;new_gt.add(query)
    valid=target!=-100
    loss=F.cross_entropy(logits[valid].float(),target[valid]) if valid.any() else logits.sum()*0
    # Birth also needs explicit calibration when no historical slots exist;
    # otherwise the single valid CE class gives zero gradient on frame1.
    birth_valid=torch.zeros(n,device=logits.device,dtype=torch.bool)
    for query,iid in candidate_map.items():
        birth_valid[query]=not (iid in seen_before and target[query]==-100)
    birth_target=torch.zeros(n,device=logits.device)
    for query in new_gt:birth_target[query]=1
    if birth_valid.any():
        loss=loss+F.binary_cross_entropy_with_logits(matching['birth_logits'][0,birth_valid].float(),birth_target[birth_valid])
    mapping=matching['candidate_to_persistent'];kind=matching['kind']
    correct=int(((mapping==target)&valid&(kind==0)).sum())+sum(int(kind[q]==1) for q in new_gt)
    predicted_matches=int((kind==0).sum());true_matches=sum(int(kind[q]==0 and mapping[q]==target[q]) for q in existing_gt)
    predicted_births=int((kind==1).sum());true_births=sum(int(kind[q]==1) for q in new_gt)
    # Counts are summed before ratios, not averaged as arbitrary batch scores.
    metrics=dict(matching_correct=correct,matching_total=int(valid.sum()),match_tp=true_matches,
                 match_pred=predicted_matches,match_gt=len((current_gt&seen_before)&active_history_gt),birth_tp=true_births,
                 birth_pred=predicted_births,birth_gt=len(current_gt-seen_before),missing_history_object_count=missing,
                 active_query_count=int(out['full']['active_mask'].sum()),new_query_count=predicted_births,
                 matched_query_count=predicted_matches,invalid_query_count=int((kind==3).sum()),
                 slot_overflow=matching['overflow'])
    return loss,metrics


def detection_loss(module,out,labels,truth,t,c):
    q=out['candidate_objects'].object_queries.float()
    with torch.autocast(q.device.type,enabled=False):
        logits=module.detection(q)[0,:,0]
        targets=logits.new_full(logits.shape,-1.)
        for index in labels:targets[index]=1
        # Pure labeled stuff proposals are actual negatives. Mixed/void or SAM
        # duplicates are ignored, not falsely supervised as background.
        sem=truth['semantic'][t]
        for index,source in enumerate(out['solo']['mask_indices']):
            mask=out['source_masks'][source].bool()
            if index not in labels and mask.any() and float(((sem<2)&mask).sum()/mask.sum())>=c.bootstrap_purity:
                targets[index]=0
        valid=targets>=0
        loss=F.binary_cross_entropy_with_logits(logits[valid],targets[valid]) if valid.any() else logits.sum()*0
        if labels:
            queries=torch.tensor(list(labels),device=q.device)
            cls=torch.tensor([labels[i]['category'] for i in labels],device=q.device)
            loss=loss+F.cross_entropy(module.class_head(module.class_ln(q[0,queries])).float(),cls)
    return loss,dict(positive_labels=int((targets==1).sum()),negative_labels=int((targets==0).sum()),
                     predicted_detections=int((logits.sigmoid()>=c.birth_threshold).sum()))


def sequence_loss(model,outputs,batch,perceptual,update,total_updates,diagnostic=False,bootstrap_total=None):
    c=model.c;truth=batch['supervision'];logs={};losses=[]
    history_map={};seen_before=set();identity=[];identity_labels=[];bootstrap_bank={}
    from streaming_v1.metrics import IdentityMetrics
    identity_tracker=IdentityMetrics()
    from .bootstrap import schedule_weight
    bootstrap_weight=schedule_weight(update,bootstrap_total or total_updates,c)
    logs['bootstrap/supervision_weight']=bootstrap_weight
    understanding_ramp=min(1.,(update+1)/max(1,c.understanding_warmup_updates))
    logs['loss/understanding_warmup_factor']=understanding_ramp
    def task_understanding(*args,**kwargs):
        kwargs.update(pixel_chunk=c.understanding_pixel_chunk,query_chunk=c.understanding_query_chunk,
                      checkpoint_loss=c.checkpoint_understanding_loss,baseline=c.baseline_understanding_loss)
        return understanding_loss(*args,**kwargs)
    # A2 LPIPS ramp: zero for first third, linear to full at half of total budget.
    lp_weight=c.lpips_weight*max(0.,min(1.,(update/total_updates-1/3)/(1/2-1/3)))
    components={k:[] for k in ('scene_reconstruction','solo_reconstruction','scene_understanding','solo_understanding','object_matching','pose','depth')}
    for t,out in enumerate(outputs):
        from .bootstrap import proposal_labels
        labels=proposal_labels(out['source_masks'],out['solo']['mask_indices'],truth['semantic'][t],truth['instance'][t],c)
        proposal_map={query:value['instance_id'] for query,value in labels.items()}
        scope=scopes(t,truth['novel_eligible'])
        observed=torch.unique(truth['instance'][:t+1][(truth['semantic'][:t+1]>=2)&(truth['semantic'][:t+1]<20)&(truth['instance'][:t+1]>0)])
        current_ids=torch.unique(truth['instance'][t][(truth['semantic'][t]>=2)&(truth['semantic'][t]<20)&(truth['instance'][t]>0)])
        indices=[i for ids in scope.values() for i in ids]
        # Render one view at a time; average views within each timestep to avoid
        # weighting late prefixes more heavily just because they have more views.
        scene_rec=[];feature_views=[];current_render=None
        for name,ids in scope.items():
            pieces=[];scope_metrics=[]
            for i in ids:
                render=model.render(out['full'],truth['c2w'][i:i+1][None],truth['intrinsics'][i:i+1][None],panoptic=(name=='current'))
                rec,metrics=rgb_terms(render,truth,[i],perceptual,c,lp_weight)
                scene_rec.append(rec);scope_metrics.append(metrics)
                feature_views.append({key:render[key] for key in ('region_mass','semantic_scores')})
                if name=='current':current_render=render
            for key in scope_metrics[0]:
                logs[f'train/step{t+1}/recon/{name}_{key}']=sum(m[key] for m in scope_metrics)/len(scope_metrics)
        under,full_map,_=task_understanding(out['full'],feature_views,truth,indices,observed)
        if t==0:
            # Same geometry and current camera: reuse RGB graph and count it once.
            solo_render=current_render;solo_rec=scene_rec[0]*0
            solo_under=under*0
            # Candidate and persistent queries differ even on frame1, so supervise
            # current candidate associations separately without decoding RGB again.
            if hasattr(model.renderer,'render_understanding'):
                solo_render_feature=model.renderer.render_understanding(out['solo'],truth['c2w'][t:t+1][None],truth['intrinsics'][t:t+1][None])
            else:
                solo_render_feature=model.render(out['solo'],truth['c2w'][t:t+1][None],truth['intrinsics'][t:t+1][None],panoptic=False)
            candidate_under,candidate_map,_=task_understanding(out['solo'],solo_render_feature,truth,[t],current_ids,proposal_map)
            # Average solo/full understanding on frame1 rather than double weight.
            under=(under+candidate_under)*.5
        else:
            solo_render=model.render(out['solo'],truth['c2w'][t:t+1][None],truth['intrinsics'][t:t+1][None],panoptic=False)
            solo_rec,solo_metrics=rgb_terms(solo_render,truth,[t],perceptual,c,lp_weight)
            solo_under,candidate_map,_=task_understanding(out['solo'],solo_render,truth,[t],current_ids,proposal_map)
            for key,value in solo_metrics.items():logs[f'train/step{t+1}/recon/solo_{key}']=value
        if t==0:
            for key in ('psnr','ssim','lpips','depth_absrel','depth_rmse'):
                src=f'train/step1/recon/current_{key}'
                if src in logs:logs[f'train/step1/recon/solo_{key}']=logs[src]
        matching,object_metrics=matching_loss(out,candidate_map,history_map,seen_before,current_ids)
        detect,detect_metrics=detection_loss(model.understanding,out,labels,truth,t,c)
        for key,value in detect_metrics.items():logs[f'detection/step{t+1}/{key}']=value
        logs[f'loss/step{t+1}/detection']=float(detect.detach())
        visibility=matching*0
        visibility_logits=out['matching']['visibility_logits'][0]
        supervised_slots=[q for q in history_map if out['previous_objects'].active_mask[0,q]]
        if supervised_slots:
            vtarget=visibility_logits.new_tensor([float(history_map[q] in set(current_ids.tolist())) for q in supervised_slots])
            visibility=F.binary_cross_entropy_with_logits(visibility_logits[supervised_slots].float(),vtarget)
        logs[f'loss/step{t+1}/visibility']=float(visibility.detach())
        logs[f'object/step{t+1}/predicted_visible_history']=int(((visibility_logits.sigmoid()>=.5)&out['previous_objects'].active_mask[0]).sum())
        bootstrap_match=matching*0;bootstrap_fuse=matching*0
        if bootstrap_weight>0:
            from .bootstrap import proposal_labels,supervision
            labels=proposal_labels(out['source_masks'],out['solo']['mask_indices'],truth['semantic'][t],truth['instance'][t],c)
            bootstrap_match,bootstrap_fuse,bootstrap_metrics=supervision(model.understanding,out,labels,bootstrap_bank,seen_before,truth,c)
            for key,value in bootstrap_metrics.items():logs[f'bootstrap/step{t+1}/{key}']=value
            logs[f'bootstrap/step{t+1}/matching_loss']=float(bootstrap_match.detach())
            logs[f'bootstrap/step{t+1}/fusion_class_loss']=float(bootstrap_fuse.detach())
        for key,value in object_metrics.items():logs[f'object/step{t+1}/{key}']=value
        identity_tracker.add(current_render['semantic'][0,0],current_render['instance'][0,0],
                             truth['semantic'][t],truth['instance'][t])
        # Retain mappings for invisible historical slots, update only assignments
        # evidenced by this prefix's GT matching (supervision bookkeeping only).
        # Track GT correspondence through predicted assignments only. GT never
        # changes routing, but supervision no longer depends on random full masks.
        for query,iid in proposal_map.items():
            slot=int(out['matching']['candidate_to_persistent'][query])
            if slot>=0:history_map[slot]=iid
        seen_before.update(int(i) for i in current_ids)
        for q,iid in candidate_map.items():
            identity.append(out['matching']['candidate_identity'][0,q]);identity_labels.append(iid)
        rotation=(out['full']['c2w'][:,:3,:3]-truth['c2w'][t:t+1,:3,:3]).square().mean()
        translation=F.smooth_l1_loss(out['full']['c2w'][:,:3,3]/c.units_per_meter,truth['c2w'][t:t+1,:3,3]/c.units_per_meter)
        pose=rotation+translation
        intrinsic=F.smooth_l1_loss(out['full']['intrinsics'][:,:2].log(),truth['intrinsics'][t:t+1,:2].log())
        logs[f'camera/step{t+1}/intrinsic_loss']=float(intrinsic.detach())
        rec=torch.stack(scene_rec).mean()
        term=rec+c.solo_weight*solo_rec+c.understanding_weight*understanding_ramp*(under+solo_under)+c.matching_weight*matching+c.pose_weight*pose
        term=term+bootstrap_weight*(c.bootstrap_matching_weight*bootstrap_match+c.bootstrap_fusion_weight*bootstrap_fuse)
        term=term+c.detection_weight*detect+c.visibility_weight*visibility+c.intrinsic_weight*intrinsic
        losses.append(term)
        for key,value in dict(scene_reconstruction=rec,solo_reconstruction=solo_rec,scene_understanding=under,
                              solo_understanding=solo_under,object_matching=matching,pose=pose).items():components[key].append(value)
        accepted=out['accepted'];a=out['admission'];gkind=a['kind'].reshape(-1,16)
        logs.update({f'admission/step{t+1}/{key}':value for key,value in dict(candidate_token_count=len(accepted),
                     accepted_token_count=int(accepted.sum()),rejected_token_count=int((~accepted).sum()),
                     acceptance_ratio=float(accepted.float().mean()),total_scene_tokens=out['num_tokens'],
                     total_scene_gaussians=out['num_gaussians'],gaussian_novelty_mean=float(a['novelty'].mean()),
                     gaussian_novelty_std=float(a['novelty'].std()),token_novelty_mean=float(a['token_novelty'].mean()),
                     redundant_gaussian_ratio=a['redundant_ratio']).items()})
        for category,name in enumerate(('existing_object','new_object','stuff','uncertain_object')):
            fraction=(gkind==category).float().mean(-1)
            if fraction.sum()>0:
                logs[f'admission/step{t+1}/{name}_acceptance_ratio']=float((fraction*accepted).sum()/fraction.sum())
        if diagnostic and out['history'] is not None:
            with torch.no_grad():
                prior=model.render(out['history'],truth['c2w'][t:t+1][None],truth['intrinsics'][t:t+1][None])
                mse=(prior['images_pred'].clamp(0,1)-truth['rgb'][t:t+1][None]).square().mean()
                psnr=float(-10*mse.clamp_min(1e-12).log10())
                logs[f'admission/step{t+1}/pre_psnr']=psnr
                logs[f'admission/step{t+1}/post_psnr']=logs[f'train/step{t+1}/recon/current_psnr']
                logs[f'admission/step{t+1}/psnr_delta']=logs[f'train/step{t+1}/recon/current_psnr']-psnr
    contrast=supervised_contrastive(torch.stack(identity) if identity else outputs[0]['full']['gaussians'].new_empty((0,c.identity_dim)),
                                    torch.tensor(identity_labels,device=outputs[0]['full']['gaussians'].device))
    total=torch.stack(losses).mean()+c.identity_weight*contrast
    logs.update({'loss/'+key:float(torch.stack(values).mean().detach()) for key,values in components.items() if values})
    logs.update({'loss/total':float(total.detach()),'loss/identity':float(contrast.detach()),
                 'object/id_switch_count':identity_tracker.result()['ID_switches']})
    depth_values=[v for k,v in logs.items() if k.startswith('train/step') and k.endswith('_depth_loss') and '/solo_' not in k]
    if depth_values:logs['loss/depth']=sum(depth_values)/len(depth_values)
    for scope in ('solo','current','history','novel'):
        for metric in ('psnr','ssim','lpips','depth_absrel','depth_rmse'):
            values=[v for k,v in logs.items() if k.startswith('train/step') and k.endswith('/'+scope+'_'+metric)]
            if values:logs[f'train/recon/{scope}_{metric}']=sum(values)/len(values)
    return total,logs
