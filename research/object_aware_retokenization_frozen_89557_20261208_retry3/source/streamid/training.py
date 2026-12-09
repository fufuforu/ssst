import math,time
import torch
from torch.nn import functional as F
from .evaluation_cameras import auxiliary_camera_prediction,render_cameras_from_auxiliary
from .losses import understanding_loss,teacher_forced_scene
from .logging import identity_accuracy
from .rendering import context_mask_nms,assemble


from .recipe import ssim_loss,schedule,geometry_terms
from .additional_supervision import context_depth_targets,render_depth_consistency,context_render_pairs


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

    GT camera poses and intrinsics are NOT read by this step. Generation only
    receives batch.inputs.images. Novel RGB reaches only auxiliary positioning.
    """
    c=model.c;truth=batch['supervision'];images=batch['inputs']['images'][None]
    n=c.context_views;v=c.novel_views
    assert c.training_camera_protocol==c.evaluation_camera_protocol=='anysplat_style_existing_causal_student'
    assert c.auxiliary_training_camera_gradients
    if images.shape[1]!=n:raise ValueError('Exactly two ordered Context observations')
    weights=schedule(update_index,total_updates)
    if optimizer is not None:
        for group in optimizer.param_groups:group['lr']=weights['lr']*group.get('lr_scale',1.)
    if c.lpips_weight and perceptual is None:raise ValueError('Configured LPIPS requires verified local weights')
    tick=time.perf_counter()
    if optimizer is not None:optimizer.zero_grad(set_to_none=True)
    if images.is_cuda:torch.cuda.reset_peak_memory_stats(images.device)
    # Same Context-first causal auxiliary traversal as evaluation. Retain its
    # student camera graph for Novel RGB; no Novel task heads/GS/ID/OME updates.
    ordered_rgb=torch.cat((images[0],truth['rgb'][n:]),0)
    auxiliary_poses,auxiliary_K=auxiliary_camera_prediction(model.backbone,ordered_rgb,camera_gradients=not getattr(c,'frozen_retoken_only',False))
    del ordered_rgb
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
        cameras,render_K,gauge=render_cameras_from_auxiliary(
            geometry['c2w'][0],k[0],auxiliary_poses,auxiliary_K,list(range(n)),list(range(n,n+v)),c.image_size,c.backbone_size,camera_gradients=not getattr(c,'frozen_retoken_only',False))
        target_cameras=cameras[n:];target_k=render_K[n:]
        if torch.is_grad_enabled() and not getattr(c,'frozen_retoken_only',False):
            assert target_cameras.requires_grad and target_k.requires_grad
        del auxiliary_poses,auxiliary_K
        mask_options={'detach_geometry_for_masks':True} if c.isolate_understanding else {}
        novel=model.renderer(gs,channels,target_cameras[None],target_k[None],differentiate_intrinsics=True,**mask_options)
        # S2Tok-inspired pair adaptation: prefix0->Context0;
        # prefix1->Context0,Context1,Novel0,Novel1. Equal pair weights.
        pairs=context_render_pairs(n);context_pairs=[];contexts=[];history=[];global_context_terms=[]
        for t,j in pairs:
            scene=scenes[t]
            rendered=model.renderer(scene['gaussians'],scene['channels'],geometry['c2w'][:,j:j+1],k[:,j:j+1],**mask_options)
            context_pairs.append(rendered)
            if j==t:contexts.append(rendered)
            else:history.append(rendered)
            if t>0: # prefix0/current local mask is already supervised; do not duplicate it
                seen={int(i) for row in diagnostic['matches'][:t+1] for i in row['matched_ids'].tolist() if i>0}
                prefix_map={raw:word for raw,word in diagnostic['id']['mapping'].items() if raw in seen}
                global_context_terms.append(global_mask_loss(rendered['masks'][0],truth['semantic'][j:j+1],truth['instance'][j:j+1],prefix_map,c.id_slots))
        history_pairs=[(t,j) for t,j in pairs if j<t]
        if c.render_depth_loss_type!='MSE':raise ValueError('Only official MSE recipe is implemented')
        reference_depth,depth_confidence=context_depth_targets(geometry,c.image_size,detach=c.render_depth_detach)
        depth_terms=[];depth_audits=[]
        for (_,j),render in zip(pairs,context_pairs):
            term,audit=render_depth_consistency(render['depth'],reference_depth[:,j:j+1],depth_confidence[:,j:j+1],
                c.render_depth_keep_fraction,detach=c.render_depth_detach,normalize_by_mean=c.render_depth_normalize_by_mean,
                use_alpha_mask=c.render_depth_use_alpha_mask,alpha=render['alpha'],alpha_threshold=c.alpha_threshold)
            depth_terms.append(term);depth_audits.append(audit)
        render_depth=torch.stack(depth_terms).mean()
        history_depth=torch.stack([term for (t,j),term in zip(pairs,depth_terms) if j<t]).mean() if history else gs.sum()*0
        context={key:torch.cat([r[key] for r in contexts],1) for key in contexts[0]}
        gb=torch.stack([x[0] for x in global_context_terms]).mean() if global_context_terms else channels.sum()*0
        gd=torch.stack([x[1] for x in global_context_terms]).mean() if global_context_terms else channels.sum()*0
        rgb=torch.cat([r['rgb'] for r in context_pairs]+[novel['rgb']],1).clamp(0,1)
        target=torch.cat([truth['rgb'][j:j+1] for _,j in pairs]+[truth['rgb'][n:]],0)[None]
        l1=(rgb-target).abs().mean();ssim=ssim_loss(rgb.flatten(0,1),target.flatten(0,1))
        with torch.autocast(images.device.type,enabled=False):
            lp=perceptual(rgb.flatten(0,1).float()*2-1,target.flatten(0,1).float()*2-1).mean() if perceptual is not None and weights['lpips'] else l1*0
        history_rgb_loss=(torch.cat([r['rgb'] for r in history],1).clamp(0,1)-torch.stack([truth['rgb'][j] for _,j in history_pairs])[None]).abs().mean() if history else l1*0
        opacity=F.relu(math.log(.1)-gs[...,3].clamp_min(1e-8).log()).mean()
        chamfer,visibility=geometry_terms(gs,geometry,weights['chamfer']>0)
        reconstruction=l1+c.ssim_weight*ssim+weights['lpips']*lp+weights['opacity']*opacity+weights['chamfer']*chamfer+visibility
        reconstruction=reconstruction+c.render_depth_weight*render_depth
        distill_depth=geometry['distill_depth'];distill_camera=geometry['distill_camera']
        reconstruction=reconstruction+.1*distill_depth+10.*distill_camera
        nb,nd=global_mask_loss(novel['masks'][0],truth['semantic'][n:],truth['instance'][n:],diagnostic['id']['mapping'],c.id_slots)
        total=reconstruction+losses['total']+c.lambda_mask*(c.novel_mask_weight*(c.mask_bce_weight*nb+c.mask_dice_weight*nd)+c.global_mask_weight*(c.mask_bce_weight*gb+c.mask_dice_weight*gd))
    if not torch.isfinite(total):raise FloatingPointError('Nonfinite training loss')
    rgb_gradient_metrics={}
    if rgb_gradient_audit:
        novel_l1=(novel['rgb'].clamp(0,1)-truth['rgb'][n:][None]).abs().mean()
        for name,value in [('pose',target_cameras),('intrinsics',target_k)]:
            grad=torch.autograd.grad(novel_l1,value,retain_graph=True,allow_unused=True)[0]
            if grad is None or not torch.isfinite(grad).all() or grad.norm()<=0:
                raise RuntimeError('Novel RGB has no finite direct '+name+' gradient')
            rgb_gradient_metrics['audit/novel_RGB_'+name+'_grad_L2']=float(grad.norm())
        isolated=[p for module in (model.reconstruction,model.backbone,model.ome) for p in module.parameters() if p.requires_grad]
        understanding_total=losses['total']+c.lambda_mask*(c.novel_mask_weight*(c.mask_bce_weight*nb+c.mask_dice_weight*nd)+c.global_mask_weight*(c.mask_bce_weight*gb+c.mask_dice_weight*gd))
        isolation_grads=torch.autograd.grad(understanding_total,isolated,retain_graph=True,allow_unused=True)
        assert all(g is None or not bool(g.detach().abs().sum()>0) for g in isolation_grads),'Understanding gradient reached reconstruction/camera/depth'
        rgb_gradient_metrics['audit/understanding_reconstruction_gradient_absent']=1.
        del isolation_grads
        extra=l1+c.ssim_weight*ssim+weights['lpips']*lp+c.render_depth_weight*render_depth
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
        # Reference-side gradient proves official detach=False, independently
        # from the rendered-depth path. Log raw and weighted actual GPU scales.
        if not c.render_depth_detach:
            reference_grad=torch.autograd.grad(render_depth,reference_depth,retain_graph=True)[0]
            norm=reference_grad.detach().float().norm()
            assert torch.isfinite(norm) and norm>0,'Depth reference side has no gradient'
            rgb_gradient_metrics['audit/depth_reference_grad_L2']=float(norm)
            rgb_gradient_metrics['audit/depth_reference_weighted_grad_L2']=float(norm*c.render_depth_weight)
            del reference_grad
        probes=list(model.reconstruction.geometry_head.parameters())
        for name,term,weight in [('RGB_L1',l1,1.),('depth_MSE',render_depth,c.render_depth_weight)]:
            grads=torch.autograd.grad(term,probes,retain_graph=True,allow_unused=True)
            norm=torch.stack([g.detach().float().square().sum() for g in grads if g is not None]).sum().sqrt()
            assert torch.isfinite(norm) and norm>0,'No finite geometry-head gradient for '+name
            rgb_gradient_metrics['audit/'+name+'_geometry_head_grad_L2']=float(norm)
            rgb_gradient_metrics['audit/'+name+'_weighted_geometry_head_grad_L2']=float(norm*weight)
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
    if getattr(c,'frozen_retoken_only',False) and getattr(model,'audit_frozen_gradients',False):
        params=[p for p in model.parameters() if p.requires_grad]
        if ome_metrics.get('generated_tokens',0)>0:
            terms=[('RGB',l1),('history',history_rgb_loss),('novel',(novel['rgb'].clamp(0,1)-truth['rgb'][n:][None]).abs().mean())]
            for name,term in terms:
                grads=torch.autograd.grad(term,params,retain_graph=True,allow_unused=True)
                norm=sum(float(g.detach().float().square().sum()) for g in grads if g is not None)**.5
                if not math.isfinite(norm) or norm<=0:raise RuntimeError('No frozen-decoder render gradient to retokenizer: '+name)
                rgb_gradient_metrics['audit/frozen_'+name+'_retoken_grad_L2']=norm
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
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
        online_rgb=torch.cat((context['rgb'],novel['rgb']),1).clamp(0,1)
        per_view=-10*(online_rgb-truth['rgb'][None]).square().flatten(2).mean(-1).clamp_min(1e-12).log10()
        row={'loss/render_depth_context':float(render_depth),'loss/render_depth_history_diagnostic':float(history_depth),
            'loss/history_context_l1_diagnostic':float(history_rgb_loss),'loss/rgb_l1':float(l1),'loss/rgb_ssim':float(ssim),'loss/rgb_lpips':float(lp),
            'supervision/history_pairs':len(history_pairs),'supervision/RGB_pairs':len(pairs)+v,
            'supervision/depth_pairs':len(depth_terms),'supervision/global_context_mask_pairs':len(global_context_terms),
            'supervision/depth_selected_pixels':sum(a['selected_pixels'] for a in depth_audits),
            'supervision/depth_used_pixels':sum(a['used_pixels'] for a in depth_audits),
            'supervision/depth_selected_coverage':sum(a['used_pixels'] for a in depth_audits)/max(1,sum(a['selected_pixels'] for a in depth_audits)),
            'supervision/depth_reference_min':min(a['reference_selected_min'] for a in depth_audits),
            'supervision/depth_reference_max':max(a['reference_selected_max'] for a in depth_audits),
            'loss/depth_distillation' :float(distill_depth),'loss/camera_distillation':float(distill_camera),'geometry/fov_min':float(geometry['camera'][...,7:].min()),'geometry/fov_max':float(geometry['camera'][...,7:].max()),'geometry/focal_min':float(geometry['intrinsics'][...,:2,:2].diagonal(dim1=-2,dim2=-1).min()),'geometry/depth_median':float(geometry['depth'].median()),'recipe/geometry_lr':weights['lr']*.1,'recipe/lr':weights['lr'],'recipe/lpips_weight':weights['lpips'],'recipe/chamfer_weight':weights['chamfer'],'loss/chamfer':float(chamfer),'loss/visibility':float(visibility),'loss/total':float(total),'loss/reconstruction':float(reconstruction),
            **{'loss/'+key:float(value) for key,value in losses.items() if key!='total'},
            'loss/causal_global_mask_bce_teacher_forced':float(gb),'loss/causal_global_mask_dice_teacher_forced':float(gd),'loss/novel_mask_bce_teacher_forced':float(nb),'loss/novel_mask_dice_teacher_forced':float(nd),
            'rec/context_psnr':float(per_view[:,:n].mean()),'rec/novel_psnr':float(per_view[:,n:].mean()),
            'memory/num_reconstruction_tokens':scenes[-1]['num_tokens'],'memory/num_gaussians':gs.shape[1],
            'memory/num_historical_object_tokens':sum(int(row['thing_valid'].sum()) for row in diagnostic['matches']),
            'memory/kv_cache_size':model.backbone.cache_bytes(),
            'runtime/peak_gpu_memory':torch.cuda.max_memory_allocated(images.device) if images.is_cuda else 0,
            'runtime/peak_reserved_gpu_memory':torch.cuda.max_memory_reserved(images.device) if images.is_cuda else 0,
            'runtime/train_step_time':time.perf_counter()-tick,
            'camera/render_only_scale':float(gauge['scale']),
            'camera/predicted_target_RGB_camera_only':1.,
            'camera/GT_camera_used':0.,
            'camera/repeated_Context_consistent':float(gauge['repeated_Context_consistent']),
            'camera/Context_relative_pose_max_abs':gauge['Context_relative_pose_max_abs'],
            'camera/Context_K_max_abs':gauge['Context_K_max_abs'],
            'camera/auxiliary_camera_gradients':float(gauge['auxiliary_camera_gradients']),
            'camera/distillation_iterations':4.,'camera/distillation_gamma':.6}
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
    return row,dict(result=result,diagnostic=diagnostic,novel=novel,context=context,history=history,history_pairs=history_pairs,context_pairs=context_pairs,render_pairs=pairs,rgb_pairs=rgb,target_pairs=target,depth_loss=render_depth,global_context_loss=(gb,gd),novel_mask_loss=(nb,nd),novel_cameras=target_cameras,novel_intrinsics=target_k,gauge=gauge,render_cameras=cameras,render_intrinsics=render_K)
