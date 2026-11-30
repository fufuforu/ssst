import math,time
import torch
from torch.nn import functional as F
from .cameras import render_camera_gauge
from .losses import understanding_loss,teacher_forced_scene
from .logging import identity_accuracy


def ssim_loss(x,y):
    mu=F.avg_pool2d(x,3,1,1);nu=F.avg_pool2d(y,3,1,1)
    vx=F.avg_pool2d(x*x,3,1,1)-mu*mu;vy=F.avg_pool2d(y*y,3,1,1)-nu*nu
    cov=F.avg_pool2d(x*y,3,1,1)-mu*nu
    return (1-((2*mu*nu+.01**2)*(2*cov+.03**2)/((mu*mu+nu*nu+.01**2)*(vx+vy+.03**2))).mean())/2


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


def step(model,batch,optimizer,perceptual=None,update=True,gradient_sync=None):
    """Four causal observations, frame-local masks + final accumulated Novel4.

    GT poses are exclusively a render-camera conversion input. Generation only
    receives batch.inputs.images. No target RGB enters the backbone.
    """
    c=model.c;truth=batch['supervision'];images=batch['inputs']['images'][None]
    if images.shape[1]!=4:raise ValueError('First baseline requires four ordered observations')
    if c.lpips_weight and perceptual is None:raise ValueError('Configured LPIPS requires verified local weights')
    tick=time.perf_counter()
    if optimizer is not None:optimizer.zero_grad(set_to_none=True)
    if images.is_cuda:torch.cuda.reset_peak_memory_stats(images.device)
    with torch.autocast(images.device.type,dtype=torch.bfloat16,enabled=images.is_cuda):
        result=model(images)
        # Local supervision uses the current predicted camera, without frame duplication.
        geometry=result['geometry'];k=geometry['intrinsics'].clone()
        k[...,:2,:]*=c.image_size/c.backbone_size
        local_truth=dict(c2w=geometry['c2w'][0],k=k[0],semantic=truth['semantic'][:4],instance=truth['instance'][:4])
        losses,diagnostic=understanding_loss(model,result,local_truth,model.renderer)
        gs,channels=teacher_forced_scene(result,diagnostic,c.id_slots)
        try:
            target_cameras,gauge=render_camera_gauge(geometry['c2w'][0],truth['c2w'][:4],truth['c2w'][4:])
        except ValueError as error:
            # The caller persists this small payload without saving images or a training graph.
            error.camera_diagnostic=dict(pred_context=geometry['c2w'][0].detach().float().cpu().tolist(),
                gt_context=truth['c2w'][:4].detach().float().cpu().tolist(),
                gt_render=truth['c2w'][4:].detach().float().cpu().tolist(),metadata=batch.get('metadata'))
            raise
        target_k=torch.zeros((4,3,3),device=images.device)
        vectors=truth['intrinsics'][4:]
        target_k[:,0,0]=vectors[:,0];target_k[:,1,1]=vectors[:,1]
        target_k[:,0,2]=vectors[:,2];target_k[:,1,2]=vectors[:,3];target_k[:,2,2]=1
        novel=model.renderer(gs,channels,target_cameras[None],target_k[None])
        # Same final accumulated scene for all four context views and Novel4 RGB.
        context=model.renderer(gs,channels,geometry['c2w'],k)
        rgb=torch.cat((context['rgb'],novel['rgb']),1).clamp(0,1)
        target=truth['rgb'][None]
        l1=(rgb-target).abs().mean();ssim=ssim_loss(rgb.flatten(0,1),target.flatten(0,1))
        with torch.autocast(images.device.type,enabled=False):
            lp=perceptual(rgb.flatten(0,1).float()*2-1,target.flatten(0,1).float()*2-1).mean() if perceptual is not None else l1*0
        opacity=F.relu(math.log(.1)-gs[...,3].clamp_min(1e-8).log()).mean()
        reconstruction=l1+c.ssim_weight*ssim+c.lpips_weight*lp+c.opacity_weight*opacity
        nb,nd=global_mask_loss(novel['masks'][0],truth['semantic'][4:],truth['instance'][4:],diagnostic['id']['mapping'],c.id_slots)
        total=reconstruction+losses['total']+c.lambda_mask*c.novel_mask_weight*(c.mask_bce_weight*nb+c.mask_dice_weight*nd)
    if not torch.isfinite(total):raise FloatingPointError('Nonfinite training loss')
    gradient_norms={}
    if update:
        total.backward()
        if gradient_sync is not None:gradient_sync()
        for name,p in model.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():raise FloatingPointError('Nonfinite gradient: '+name)
        for family in ('reconstruction','objects','identity'):
            norms=[p.grad.detach().float().norm() for p in getattr(model,family).parameters() if p.grad is not None]
            gradient_norms['grad/'+family]=float(torch.stack(norms).norm()) if norms else 0.
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
        optimizer.step()
    with torch.no_grad():
        per_view=-10*(rgb-target).square().flatten(2).mean(-1).clamp_min(1e-12).log10()
        row={'loss/total':float(total),'loss/reconstruction':float(reconstruction),
            **{'loss/'+key:float(value) for key,value in losses.items() if key!='total'},
            'loss/novel_mask_bce_teacher_forced':float(nb),'loss/novel_mask_dice_teacher_forced':float(nd),
            'rec/context_psnr':float(per_view[:,:4].mean()),'rec/novel_psnr':float(per_view[:,4:].mean()),
            'memory/num_reconstruction_tokens':4*c.tokens_per_frame,'memory/num_gaussians':gs.shape[1],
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
        row.update(identity_accuracy(diagnostic['id']['logits'],diagnostic['id']['targets'],diagnostic['id']['eligible'],c.id_slots))
        row.update(gradient_norms)
    return row,dict(result=result,diagnostic=diagnostic,novel=novel,context=context,gauge=gauge)
