"""Render-only camera gauge conversion; never called by scene construction.

Official StreamVGGT predicts a common, non-metric scene gauge. The previous
metric-Omega constant .15 cannot be copied into that gauge. Use observed
context camera poses only to express supplied render cameras in prediction
coordinates, without target RGB, target depth, or target-feature alignment.
"""
import torch


@torch.no_grad()
def render_camera_gauge(pred_context,gt_context,gt_render):
    if len(pred_context)<2 or len(gt_context)!=len(pred_context):
        raise ValueError('Metric novel-camera scale is unobservable from one camera pose')
    rotation=pred_context[0,:3,:3]@gt_context[0,:3,:3].T
    source=(gt_context[:,:3,3]-gt_context[0,:3,3])@rotation.T
    target=pred_context[:,:3,3]-pred_context[0,:3,3]
    denominator=source.square().sum()
    if denominator<1e-8: raise ValueError('Context camera translation baseline is degenerate')
    scale=(source*target).sum()/denominator
    if not torch.isfinite(scale) or scale<=0: raise ValueError('Invalid render-only scene scale')
    translation=pred_context[0,:3,3]-scale*(rotation@gt_context[0,:3,3])
    result=gt_render.clone()
    result[:,:3,:3]=rotation@gt_render[:,:3,:3]
    result[:,:3,3]=scale*(gt_render[:,:3,3]@rotation.T)+translation
    residual=(scale*source-target).norm(dim=-1)
    return result,dict(scale=scale,rotation=rotation,translation=translation,
        context_translation_rmse=residual.square().mean().sqrt(),
        uses_target_rgb=False,uses_target_geometry=False,uses_context_poses_for_render_only=True)
