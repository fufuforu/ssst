import math,time
import torch
from torch.nn import functional as F
from .cameras import render_camera_gauge
from .losses import understanding_loss,teacher_forced_scene
from .logging import identity_accuracy
from .rendering import context_mask_nms,assemble


from .recipe import ssim_loss,schedule,geometry_terms
from .additional_supervision import context_depth_targets,render_depth_consistency,historical_context_pairs


def global_mask_loss(pred,semantic,instance,mapping,slots):
    seen=torch.tensor(list(mapping),device=instance.device)
    valid=(semantic<20)&((semantic<2)|torch.isin(instance,seen))
    bce=dice=pred.sum()*0;count=0
    channels=[(slots+cls,(semantic==cls)) for cls in (0,1)]
    channels += [(word,(instance==raw)&(semantic>=2)) for raw,word in mapping.items()]
    for channel,target in channels:
        if not (target&valid).any() or not valid.any():continue
        p=pred[:,channel][valid].clamp(1e-6,1-1e-6);y=target[valid].float()
        with torch.autocast(p.device.type,enabled=False):
            bce=bce+F.binary_cross_entropy(p.float(),y.float())
        dice=dice+1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1);count+=1
    return bce/max(1,count),dice/max(1,count)



def clip_training_gradients(model):
    if model.c.isolate_understanding:
        reconstruction=[p for module in (model.reconstruction,model.backbone,model.ome) for p in module.parameters() if p.requires_grad]
        understanding=[p for module in (model.objects,model.identity) for p in module.parameters() if p.requires_grad]
        return {'clip/reconstruction_pre_norm':float(torch.nn.utils.clip_grad_norm_(reconstruction,1.)),
                'clip/understanding_pre_norm':float(torch.nn.utils.clip_grad_norm_(understanding,1.))}
    return {'clip/total_pre_norm':float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.))}


def step(model,batch,optimizer,perceptual=None,update=True,gradient_sync=None,update_index=0,total_updates=4172,rgb_gradient_audit=False):
    """Causal prefix Context RGB/global masks, local masks, final Novel2.

    GT poses are exclusively a render-camera conversion input. Generation only
    receives batch.inputs.images. No target RGB enters the backbone.
    """
    c=model.c;truth=batch['supervision'];images=batch['inputs']['images'][None]
    n=c.context_views;v=c.novel_views
    if images.shape[1]!=n:raise ValueError('Exactly two ordered Context observations')
    weights=schedule(update_index,total_updates)
    if optimizer is not None:
        for group in optimizer.param_groups:group['lr']=weights['lr']*group.get('lr_scale',1.)
    if c.lpips_weight and perceptual is None:raise ValueError('Configured LPIPS requires verified local weights')
    tick=time.perf_counter()
    if optimizer is not None:optimizer.zero_grad(set_to_none=True)
    if images.is_cuda:torch.cuda.reset_peak_memory_stats(images.device)
    with torch.autocast(images.device.type,dtype=torch.bfloat16,enabled=images.is_cuda):
        result=model(images)
        # Local supervision uses the current predicted camera, without frame duplication.
        geometry=result['geometry'];k=geometry['intrinsics'].clone()
        k[...,:2,:]*=c.image_size/c.backbone_size
        local_truth=dict(c2w=geometry['c2w'][0].detach(),k=k[0].detach(),semantic=truth['semantic'][:n],instance=truth['instance'][:n])
        losses,diagnostic=understanding_loss(model,result,local_truth,model.renderer)
        gs,channels=teacher_forced_scene(result,diagnostic,c.id_slots)
        scenes,ome_metrics=model.training_scenes(result,channels)
        gs,channels=scenes[-1]['gaussians'],scenes[-1]['channels']
        try:
            target_cameras,gauge=render_camera_gauge(geometry['c2w'][0],truth['c2w'][:n],truth['c2w'][n:])
        except ValueError as error:
            # The caller persists this small payload without saving images or a training graph.
            error.camera_diagnostic=dict(pred_context=geometry['c2w'][0].detach().float().cpu().tolist(),
                gt_context=truth['c2w'][:n].detach().float().cpu().tolist(),
                gt_render=truth['c2w'][n:].detach().float().cpu().tolist(),metadata=batch.get('metadata'))
            raise
        target_k=torch.zeros((v,3,3),device=images.device)
        vectors=truth['intrinsics'][n:]
        target_k[:,0,0]=vectors[:,0];target_k[:,1,1]=vectors[:,1]
        target_k[:,0,2]=vectors[:,2];target_k[:,1,2]=vectors[:,3];target_k[:,2,2]=1
        mask_options={'detach_geometry_for_masks':True} if c.isolate_understanding else {}
        novel=model.renderer(gs,channels,target_cameras[None],target_k[None],**mask_options)
        # Strict prefixes: frame0 never reads GS1, frame1 reads GS0+GS1.
        contexts=[];global_context_terms=[]
        for t in range(n):
            prefix_gs,prefix_channels=scenes[t]['gaussians'],scenes[t]['channels']
            rendered=model.renderer(prefix_gs,prefix_channels,geometry['c2w'][:,t:t+1],k[:,t:t+1],**mask_options)
            contexts.append(rendered)
            if t>0:  # first frame global mask equals its local scene; do not duplicate
                seen={int(i) for row in diagnostic['matches'][:t+1] for i in row['matched_ids'].tolist() if i>0}
                prefix_map={raw:word for raw,word in diagnostic['id']['mapping'].items() if raw in seen}
                global_context_terms.append(global_mask_loss(rendered['masks'][0],truth['semantic'][t:t+1],truth['instance'][t:t+1],prefix_map,c.id_slots))
        # Revisit earlier observations using the UPDATED prefix scene. Saved
        # online Context renders above remain immutable and causal.
        history_pairs=historical_context_pairs(n);history=[]
        for t,j in history_pairs:
            history.append(model.renderer(scenes[t]['gaussians'],scenes[t]['channels'],geometry['c2w'][:,j:j+1],k[:,j:j+1],**mask_options))
        reference_depth,depth_confidence=context_depth_targets(geometry,c.image_size)
        depth_terms=[];depth_audits=[]
        for j,render in enumerate(contexts):
            term,audit=render_depth_consistency(render['depth'],render['alpha'],reference_depth[:,j:j+1],depth_confidence[:,j:j+1],c.render_depth_keep_fraction,c.alpha_threshold)
            depth_terms.append(term);depth_audits.append(audit)
        render_depth=torch.stack(depth_terms).mean()
        history_depth_terms=[];history_depth_audits=[]
        for (_,j),render in zip(history_pairs,history):
            term,audit=render_depth_consistency(render['depth'],render['alpha'],reference_depth[:,j:j+1],depth_confidence[:,j:j+1],c.render_depth_keep_fraction,c.alpha_threshold)
            history_depth_terms.append(term);history_depth_audits.append(audit)
        history_depth=torch.stack(history_depth_terms).mean() if history_depth_terms else gs.sum()*0
        context={key:torch.cat([r[key] for r in contexts],1) for key in contexts[0]}
        gb=torch.stack([x[0] for x in global_context_terms]).mean() if global_context_terms else channels.sum()*0
        gd=torch.stack([x[1] for x in global_context_terms]).mean() if global_context_terms else channels.sum()*0
        rgb=torch.cat((context['rgb'],novel['rgb']),1).clamp(0,1)
        target=truth['rgb'][None]
        l1=(rgb-target).abs().mean();ssim=ssim_loss(rgb.flatten(0,1),target.flatten(0,1))
        with torch.autocast(images.device.type,enabled=False):
            lp=perceptual(rgb.flatten(0,1).float()*2-1,target.flatten(0,1).float()*2-1).mean() if perceptual is not None and weights['lpips'] else l1*0
        history_l1=history_ssim=history_lp=l1*0
        if history:
            history_rgb=torch.cat([r['rgb'] for r in history],1).clamp(0,1)
            history_target=torch.stack([truth['rgb'][j] for _,j in history_pairs])[None]
            history_l1=(history_rgb-history_target).abs().mean()
            history_ssim=ssim_loss(history_rgb.flatten(0,1),history_target.flatten(0,1))
            with torch.autocast(images.device.type,enabled=False):
                if perceptual is not None and weights['lpips']:
                    history_lp=perceptual(history_rgb.flatten(0,1).float()*2-1,history_target.flatten(0,1).float()*2-1).mean()
        history_rgb_loss=history_l1+c.ssim_weight*history_ssim+weights['lpips']*history_lp
        opacity=F.relu(math.log(.1)-gs[...,3].clamp_min(1e-8).log()).mean()
        chamfer,visibility=geometry_terms(gs,geometry,weights['chamfer']>0)
        reconstruction=l1+c.ssim_weight*ssim+weights['lpips']*lp+weights['opacity']*opacity+weights['chamfer']*chamfer+visibility
        reconstruction=reconstruction+c.history_context_weight*history_rgb_loss+c.render_depth_weight*(render_depth+c.history_context_weight*history_depth)
        distill_depth=geometry['distill_depth'];distill_camera=geometry['distill_camera']
        reconstruction=reconstruction+.1*distill_depth+10.*distill_camera
        nb,nd=global_mask_loss(novel['masks'][0],truth['semantic'][n:],truth['instance'][n:],diagnostic['id']['mapping'],c.id_slots)
        total=reconstruction+losses['total']+c.lambda_mask*(c.novel_mask_weight*(c.mask_bce_weight*nb+c.mask_dice_weight*nd)+c.global_mask_weight*(c.mask_bce_weight*gb+c.mask_dice_weight*gd))
    if not torch.isfinite(total):raise FloatingPointError('Nonfinite training loss')
    rgb_gradient_metrics={}
    if rgb_gradient_audit:
        isolated=[p for module in (model.reconstruction,model.backbone,model.ome) for p in module.parameters() if p.requires_grad]
        understanding_total=losses['total']+c.lambda_mask*(c.novel_mask_weight*(c.mask_bce_weight*nb+c.mask_dice_weight*nd)+c.global_mask_weight*(c.mask_bce_weight*gb+c.mask_dice_weight*gd))
        isolation_grads=torch.autograd.grad(understanding_total,isolated,retain_graph=True,allow_unused=True)
        assert all(g is None or not bool(g.detach().abs().sum()>0) for g in isolation_grads),'Understanding gradient reached reconstruction/camera/depth'
        rgb_gradient_metrics['audit/understanding_reconstruction_gradient_absent']=1.
        del isolation_grads
        extra=c.history_context_weight*history_rgb_loss+c.render_depth_weight*(render_depth+c.history_context_weight*history_depth)
        up=[p for module in (model.objects,model.identity) for p in module.parameters() if p.requires_grad]
        ug=torch.autograd.grad(extra,up,retain_graph=True,allow_unused=True)
        assert all(g is None or not bool(g.detach().abs().sum()>0) for g in ug),'Extra reconstruction loss leaked to understanding'
        rgb_gradient_metrics['audit/extra_understanding_gradient_absent']=1.
        del ug
        for name,term in [('render_depth',render_depth),('history_context',history_rgb_loss)]:
            params=[p for p in model.reconstruction.parameters() if p.requires_grad]
            grads=torch.autograd.grad(term,params,retain_graph=True,allow_unused=True)
            magnitude=sum(float(g.detach().float().abs().sum()) for g in grads if g is not None)
            assert magnitude>0 and math.isfinite(magnitude),'No finite reconstruction gradient: '+name
            rgb_gradient_metrics['audit/'+name+'_reconstruction_gradient_L1']=magnitude
            del grads
        mask_parameters=list(model.objects.anchor_projection.parameters())+list(model.objects.object_projection.parameters())
        mask_grads=torch.autograd.grad(losses['mask_bce']+losses['mask_dice'],mask_parameters,retain_graph=True,allow_unused=True)
        assert any(g is not None and bool(g.detach().abs().sum()>0) for g in mask_grads),'No membership learning gradient'
        rgb_gradient_metrics['audit/membership_gradients_present']=1.
        del mask_grads
        for name in ('student_camera','student_depth'):
            params=[p for p in getattr(model.backbone,name).parameters() if p.requires_grad]
            grads=torch.autograd.grad(l1,params,retain_graph=True,allow_unused=True)
            norm=sum(g.detach().float().square().sum() for g in grads if g is not None).sqrt()
            if not torch.isfinite(norm) or norm<=0:raise RuntimeError('No finite RGB gradient to '+name)
            rgb_gradient_metrics['audit/rgb_grad_'+name]=float(norm)
            del grads
    if rgb_gradient_audit:
        rgb_gradient_metrics['audit/rgb_grad_ome']=0.
        rgb_gradient_metrics['audit/rgb_grad_gs_group_encoder']=0.
        if ome_metrics['matched_tokens']>0:
            named=list(model.ome.named_parameters())
            grads=torch.autograd.grad(l1,[p for _,p in named],retain_graph=True,allow_unused=True)
            finite=[g.detach().float().square().sum() for g in grads if g is not None]
            norm=torch.stack(finite).sum().sqrt() if finite else l1.new_zeros(())
            group=[g.detach().float().square().sum() for (name,_),g in zip(named,grads) if name.startswith('group_encoder.') and g is not None]
            gn=torch.stack(group).sum().sqrt() if group else l1.new_zeros(())
            assert torch.isfinite(norm) and norm>0 and torch.isfinite(gn) and gn>0,'Matched OME must learn from RGB including GroupEncoder'
            rgb_gradient_metrics['audit/rgb_grad_ome']=float(norm)
            rgb_gradient_metrics['audit/rgb_grad_gs_group_encoder']=float(gn)
            del grads
    gradient_norms={};clip_metrics={}
    if update:
        total.backward()
        if gradient_sync is not None:gradient_sync()
        for name,p in model.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():raise FloatingPointError('Nonfinite gradient: '+name)
        for family in ('reconstruction','objects','identity','backbone','ome'):
            norms=[p.grad.detach().float().norm() for p in getattr(model,family).parameters() if p.grad is not None]
            gradient_norms['grad/'+family]=float(torch.stack(norms).norm()) if norms else 0.
        group=[p.grad.detach().float().norm() for p in model.ome.group_encoder.parameters() if p.grad is not None]
        gradient_norms['grad/ome_group_encoder']=float(torch.stack(group).norm()) if group else 0.
        clip_metrics=clip_training_gradients(model)
        optimizer.step()
    with torch.no_grad():
        per_view=-10*(rgb-target).square().flatten(2).mean(-1).clamp_min(1e-12).log10()
        row={'loss/render_depth_context':float(render_depth),'loss/render_depth_history':float(history_depth),
            'loss/history_context_rgb':float(history_rgb_loss),'loss/history_context_l1':float(history_l1),
            'loss/history_context_ssim':float(history_ssim),'loss/history_context_lpips':float(history_lp),
            'supervision/history_pairs':len(history_pairs),
            'supervision/depth_selected_pixels':sum(a['selected_pixels'] for a in depth_audits),
            'supervision/depth_covered_pixels':sum(a['covered_pixels'] for a in depth_audits),
            'supervision/depth_selected_coverage':sum(a['covered_pixels'] for a in depth_audits)/max(1,sum(a['selected_pixels'] for a in depth_audits)),
            'supervision/history_depth_selected_coverage':sum(a['covered_pixels'] for a in history_depth_audits)/max(1,sum(a['selected_pixels'] for a in history_depth_audits)),
            'loss/depth_distillation' :float(distill_depth),'loss/camera_distillation':float(distill_camera),'geometry/fov_min':float(geometry['camera'][...,7:].min()),'geometry/fov_max':float(geometry['camera'][...,7:].max()),'geometry/focal_min':float(geometry['intrinsics'][...,:2,:2].diagonal(dim1=-2,dim2=-1).min()),'geometry/depth_median':float(geometry['depth'].median()),'recipe/geometry_lr':weights['lr']*.1,'recipe/lr':weights['lr'],'recipe/lpips_weight':weights['lpips'],'recipe/chamfer_weight':weights['chamfer'],'loss/chamfer':float(chamfer),'loss/visibility':float(visibility),'loss/total':float(total),'loss/reconstruction':float(reconstruction),
            **{'loss/'+key:float(value) for key,value in losses.items() if key!='total'},
            'loss/causal_global_mask_bce_teacher_forced':float(gb),'loss/causal_global_mask_dice_teacher_forced':float(gd),'loss/novel_mask_bce_teacher_forced':float(nb),'loss/novel_mask_dice_teacher_forced':float(nd),
            'rec/context_psnr':float(per_view[:,:n].mean()),'rec/novel_psnr':float(per_view[:,n:].mean()),
            'memory/num_reconstruction_tokens':n*c.tokens_per_frame,'memory/num_gaussians':gs.shape[1],
            'memory/num_historical_object_tokens':sum(int(row['thing_valid'].sum()) for row in diagnostic['matches']),
            'memory/kv_cache_size':model.backbone.cache_bytes(),
            'runtime/peak_gpu_memory':torch.cuda.max_memory_allocated(images.device) if images.is_cuda else 0,
            'runtime/train_step_time':time.perf_counter()-tick,
            'camera/render_only_scale':float(gauge['scale']),
            'camera/context_translation_relative_rmse':float(gauge['context_translation_relative_rmse']),
            'camera/context_translation_rmse':float(gauge['context_translation_rmse']),
            'camera/context_trajectory_cosine':float(gauge['context_trajectory_cosine']),
            'camera/legacy_signed_ls_scale':float(gauge['legacy_signed_ls_scale']),
            'camera/context_pose_direction_inconsistent':float(gauge['context_pose_direction_inconsistent']),
            'camera/context_rotation_error_degrees_mean':float(gauge['context_rotation_error_degrees_mean'])}
        ious=[];correct=positive_count=effective=unsupported=0;void_pixels=fg_pixels=0
        for t,match in enumerate(diagnostic['matches']):
            pred=diagnostic['renders'][t]['masks'][0,0];a=diagnostic['renders'][t]['alpha'][0,0,0]
            ps=result['class_logits'][0,t].softmax(-1);meta=result['query_support'][t]
            keep,_=context_mask_nms(ps,pred,a,match['thing_query'],c.mask_nms_iou)
            assembled=assemble(pred[None],a[None,None],ps,match['thing_query'],meta['stuff_indices'],keep)
            effective+=int(assembled['kept'].sum());unsupported+=match['unsupported_GT_count']
            qi=match['positive_queries'];ki=match['positive_gt_columns']
            if len(qi):
                pm=(pred[qi]>=.5)&(a>.05);gt=match['gt']['masks'][ki].bool();valid=match['gt']['valid']
                ious.extend((((pm & gt)&valid).flatten(1).sum(-1)/((pm|gt)&valid).flatten(1).sum(-1).clamp_min(1)).tolist())
                positive_count+=len(qi);correct+=int((ps[qi].argmax(-1)==match['labels'][qi]).sum())
            fg=(truth['semantic'][t]>=2)&(truth['semantic'][t]<20)&(truth['instance'][t]>0)
            fg_pixels+=int(fg.sum());void_pixels+=int((fg&(assembled['semantic'][0]==255)).sum())
        row.update({'diagnostic/local_mask_iou':sum(ious)/len(ious) if ious else 0.,
            'diagnostic/matched_query_class_correct':correct,'diagnostic/matched_query_count':positive_count,
            'diagnostic/matched_query_class_accuracy':correct/max(1,positive_count),
            'diagnostic/effective_Thing_queries':effective/n,'diagnostic/unsupported_GT_count':unsupported,
            'diagnostic/local_foreground_void_pixels':void_pixels,'diagnostic/local_foreground_pixels':fg_pixels,
            'diagnostic/local_foreground_void_fraction':void_pixels/max(1,fg_pixels)})
        row.update(identity_accuracy(diagnostic['id']['logits'],diagnostic['id']['targets'],diagnostic['id']['eligible'],c.id_slots))
        id_info=diagnostic['id'];eligible=id_info['eligible'];target_ids=id_info['targets'];pred_ids=id_info['logits'].argmax(-1)
        for label,mask in [('existing',eligible&(target_ids!=c.id_slots)),('new',eligible&(target_ids==c.id_slots))]:
            row['id/'+label+'_count']=int(mask.sum());row['id/'+label+'_correct']=int(((pred_ids==target_ids)&mask).sum())
        if getattr(model.identity,'is_explicit',False):
            pnew=id_info['logits'][...,-1].exp();oldword=id_info['logits'][...,:c.id_slots].argmax(-1)
            calibrated=torch.where(pnew>model.identity.threshold,torch.full_like(oldword,c.id_slots),oldword)
            row['id/NEW_threshold']=model.identity.threshold
            row['id/threshold_is_fixed']=1.
            for label,mask in [('existing',eligible&(target_ids!=c.id_slots)),('new',eligible&(target_ids==c.id_slots))]:
                row['id/fixed_teacher_forced_'+label+'_accuracy']=float((calibrated[mask]==target_ids[mask]).float().mean()) if mask.any() else None
            row['id/teacher_forced_pNEW_mean']=float(pnew[eligible].mean()) if eligible.any() else None
            old=eligible&(target_ids!=c.id_slots);new=eligible&(target_ids==c.id_slots)
            row['id/fixed_teacher_forced_existing_to_NEW_FPR']=float((pnew[old]>model.identity.threshold).float().mean()) if old.any() else None
            for label,mask in [('old',old),('new',new)]:
                row['id/teacher_forced_pNEW_'+label+'_mean']=float(pnew[mask].mean()) if mask.any() else None

        row.update({'ome/'+key:value for key,value in ome_metrics.items()})
        row.update(gradient_norms);row.update(clip_metrics);row.update(rgb_gradient_metrics)
        row['understanding/object_queries']=float(result['query_valid'].sum(-1).float().mean())
        row['understanding/mean_superpoint_queries']=sum(model.objects.last_query_counts)/len(model.objects.last_query_counts)
    return row,dict(result=result,diagnostic=diagnostic,novel=novel,context=context,history=history,history_pairs=history_pairs,gauge=gauge)
