"""Context-only positive metric scale for render cameras, outside autocast.

Scale is estimated from observed camera baseline lengths, not a signed dot
product of two imperfect trajectories. This cannot repair pose direction errors:
their residual and cosine remain explicit diagnostics. No RGB/depth or target
pose participates in estimating the conversion. Scene construction is unchanged.
"""
import torch


@torch.no_grad()
def render_camera_gauge(pred_context,gt_context,gt_render):
    if pred_context.ndim!=3 or pred_context.shape[-2:]!=(4,4):
        raise ValueError('Expected predicted Context c2w [T,4,4]')
    if gt_context.shape!=pred_context.shape or len(pred_context)<2:
        raise ValueError('Metric novel-camera scale needs at least two matched Context cameras')
    if gt_render.ndim!=3 or gt_render.shape[-2:]!=(4,4):
        raise ValueError('Expected render c2w [V,4,4]')
    if not pred_context.is_floating_point():raise ValueError('Camera poses must be floating point')
    # no_grad alone does not disable the BF16 autocast surrounding the train step.
    with torch.autocast(pred_context.device.type,enabled=False):
        pred=pred_context.double();gt=gt_context.to(device=pred.device,dtype=torch.float64)
        render=gt_render.to(device=pred.device,dtype=torch.float64)
        if not all(torch.isfinite(x).all() for x in (pred,gt,render)):
            raise ValueError('Nonfinite Context/render pose; cannot calibrate render gauge')
        rotation=pred[0,:3,:3]@gt[0,:3,:3].T
        source=(gt[:,:3,3]-gt[0,:3,3])@rotation.T
        target=pred[:,:3,3]-pred[0,:3,3]
        # Upper triangle counts each observed-camera baseline once. RMS lengths
        # obey |dy| = s |dx| for a true similarity, independent of its rotation.
        i,j=torch.triu_indices(len(pred),len(pred),offset=1,device=pred.device)
        source_pairs=source[j]-source[i];target_pairs=target[j]-target[i]
        source_energy=source_pairs.square().sum();target_energy=target_pairs.square().sum()
        if source_energy<=1e-12:
            raise ValueError('Context GT camera translation baseline is degenerate; metric scale unobservable')
        if target_energy<=1e-12:
            raise ValueError('Predicted Context camera translation collapsed; metric scale unobservable')
        scale=(target_energy/source_energy).sqrt()
        translation=pred[0,:3,3]-scale*(rotation@gt[0,:3,3])
        result=render.clone();result[:,:3,:3]=rotation@render[:,:3,:3]
        result[:,:3,3]=scale*(render[:,:3,3]@rotation.T)+translation
        denominator=source.square().sum();dot=(source*target).sum()
        signed_ls=dot/denominator if denominator>1e-30 else dot*0
        cosine=dot/(source.norm()*target.norm()).clamp_min(1e-30)
        residual=(scale*source-target).norm(dim=-1)
        relative=residual.square().mean().sqrt()/target.square().sum(-1).mean().sqrt().clamp_min(1e-12)
        predicted_rotations=rotation@gt[:,:3,:3]
        delta=predicted_rotations.transpose(-1,-2)@pred[:,:3,:3]
        rotation_error=((delta.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1).acos()
        report=dict(scale=scale.float(),rotation=rotation.float(),translation=translation.float(),
            scale_method='context_pairwise_RMS_baseline_ratio',calibration_dtype='float64_autocast_disabled',
            context_translation_rmse=residual.square().mean().sqrt().float(),
            context_translation_relative_rmse=relative.float(),context_trajectory_cosine=cosine.float(),
            context_rotation_error_degrees_mean=(rotation_error.mean()*180/torch.pi).float(),
            legacy_signed_ls_scale=signed_ls.float(),context_pose_direction_inconsistent=bool(cosine<=0),
            context_gt_pairwise_rms=(source_energy/len(i)).sqrt().float(),
            context_pred_pairwise_rms=(target_energy/len(i)).sqrt().float(),
            uses_target_rgb=False,uses_target_geometry=False,uses_context_poses_for_render_only=True)
        return result.to(dtype=torch.float32),report
