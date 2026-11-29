"""GT identity lives only in supervision; inference never receives this mapping."""
import torch
from torch.nn import functional as F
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


def sequence_loss(model,outputs,batch,perceptual,update,total_updates,diagnostic=False,bootstrap_total=None):
    c=model.c;truth=batch['supervision'];logs={};losses=[]
    from .supervision import TrackletCriterion
    criterion=TrackletCriterion(c);identity=[];identity_labels=[]
    from streaming_v1.metrics import IdentityMetrics
    identity_tracker=IdentityMetrics()
    understanding_ramp=min(1.,(update+1)/max(1,c.understanding_warmup_updates))
    logs['loss/understanding_warmup_factor']=understanding_ramp
    def task_understanding(*args,**kwargs):
        kwargs.update(pixel_chunk=c.understanding_pixel_chunk,query_chunk=c.understanding_query_chunk,
                      checkpoint_loss=c.checkpoint_understanding_loss,baseline=c.baseline_understanding_loss)
        return understanding_loss(*args,**kwargs)
    # A2 LPIPS ramp: zero for first third, linear to full at half of total budget.
    lp_weight=c.lpips_weight*max(0.,min(1.,(update/total_updates-1/3)/(1/2-1/3)))
    components={k:[] for k in ('scene_reconstruction','solo_reconstruction','scene_understanding','solo_understanding','object_propagation','pose','depth')}
    for t,out in enumerate(outputs):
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
        if t==0 and hasattr(model.renderer,'render_understanding'):
            discovery_render=model.renderer.render_understanding(out['solo'],truth['c2w'][t:t+1][None],truth['intrinsics'][t:t+1][None])
        else:discovery_render=model.render(out['solo'],truth['c2w'][t:t+1][None],truth['intrinsics'][t:t+1][None],panoptic=False)
        lifecycle,object_metrics,proposal_map,history_map,known_labels=criterion.step(out,discovery_render,truth,t,memory_render=current_render)
        under,full_map,_=task_understanding(out['full'],feature_views,truth,indices,observed,history_map,known_labels=known_labels)
        if t==0:
            # Same geometry and current camera: reuse RGB graph and count it once.
            solo_render=current_render;solo_rec=scene_rec[0]*0
            solo_under=under*0
            # Same persistent queries, different candidate/full Token evidence;
            # supervise the solo associations without decoding RGB again.
            solo_render_feature=discovery_render
            candidate_under,candidate_map,_=task_understanding(out['solo'],solo_render_feature,truth,[t],current_ids,history_map,known_labels=known_labels)
            # Average solo/full understanding on frame1 rather than double weight.
            under=(under+candidate_under)*.5
        else:
            solo_render=discovery_render
            solo_rec,solo_metrics=rgb_terms(solo_render,truth,[t],perceptual,c,lp_weight)
            solo_under,candidate_map,_=task_understanding(out['solo'],solo_render,truth,[t],current_ids,history_map,known_labels=known_labels)
            for key,value in solo_metrics.items():logs[f'train/step{t+1}/recon/solo_{key}']=value
        if t==0:
            for key in ('psnr','ssim','lpips','depth_absrel','depth_rmse'):
                src=f'train/step1/recon/current_{key}'
                if src in logs:logs[f'train/step1/recon/solo_{key}']=logs[src]
        for key,value in object_metrics.items():logs[f'object/step{t+1}/{key}']=value
        identity_tracker.add(current_render['semantic'][0,0],current_render['instance'][0,0],
                             truth['semantic'][t],truth['instance'][t])
        for q,iid in history_map.items():
            if iid in set(current_ids.tolist()):
                identity.append(out['slot_objects'].identity_embeddings[0,q]);identity_labels.append(iid)
        rotation=(out['full']['c2w'][:,:3,:3]-truth['c2w'][t:t+1,:3,:3]).square().mean()
        translation=F.smooth_l1_loss(out['full']['c2w'][:,:3,3]/c.units_per_meter,truth['c2w'][t:t+1,:3,3]/c.units_per_meter)
        pose=rotation+translation
        intrinsic=F.smooth_l1_loss(out['full']['intrinsics'][:,:2].log(),truth['intrinsics'][t:t+1,:2].log())
        logs[f'camera/step{t+1}/intrinsic_loss']=float(intrinsic.detach())
        rec=torch.stack(scene_rec).mean()
        term=rec+c.solo_weight*solo_rec+c.understanding_weight*understanding_ramp*(under+solo_under)+lifecycle+c.pose_weight*pose
        term=term+c.intrinsic_weight*intrinsic
        losses.append(term)
        for key,value in dict(scene_reconstruction=rec,solo_reconstruction=solo_rec,scene_understanding=under,
                              solo_understanding=solo_under,object_propagation=lifecycle,pose=pose).items():components[key].append(value)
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
