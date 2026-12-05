"""Internal 1625-window validation uses causal Online Context + final Novel."""
import torch
from .evaluation_cameras import evaluation_render_cameras
from .rendering import panoptic
from .diagnostics import diagnose_frames,foreground_void
from .metrics import SegmentationMetrics
from .recipe import ssim_loss


@torch.no_grad()
def evaluate(model,batch,perceptual=None,visual_directory=None,camera_protocol=None):
    was_training=model.training;model.eval();model.reset();c=model.c;truth=batch['supervision'];n=c.context_views
    frames=[model.step(image[None]) for image in batch['inputs']['images']];scene=model.scene()
    cameras=torch.cat([f['geometry']['c2w'] for f in frames],1)
    vectors=truth['intrinsics'];gt_k=torch.zeros(len(vectors),3,3,device=cameras.device)
    gt_k[:,0,0]=vectors[:,0];gt_k[:,1,1]=vectors[:,1];gt_k[:,0,2]=vectors[:,2];gt_k[:,1,2]=vectors[:,3];gt_k[:,2,2]=1
    all_cameras,all_k,gauge=evaluation_render_cameras(model,frames,truth['rgb'],range(n),range(n,n+c.novel_views),camera_protocol,truth['c2w'],gt_k)
    target_cameras=all_cameras[n:];k=all_k[n:]
    novel=model.renderer(scene['gaussians'],scene['channels'],target_cameras[None],k[None])
    npred=panoptic(novel['masks'][0],model.memory,c.id_slots,alpha=novel['alpha'][0])
    rgb=torch.cat([f['online_render']['rgb'] for f in frames]+[novel['rgb']],1).clamp(0,1)
    sem=torch.cat([f['online_prediction']['semantic'] for f in frames]+[npred['semantic']],0)
    ids=torch.cat([f['online_prediction']['instance'] for f in frames]+[npred['instance']],0)
    d=diagnose_frames(model,frames,truth['semantic'][:n],truth['instance'][:n])
    rows={'camera/render_only_scale':float(gauge['scale']),
        'camera/predicted_target_RGB_camera_only':float(gauge['uses_target_RGB_for_camera']),'camera/GT_camera_used':float(gauge['uses_GT']),
        'camera/repeated_Context_consistent':float(gauge['repeated_Context_consistent']),
        'diagnostic/local_mask_iou':d['local_mask_iou_sum']/max(1,d['local_mask_iou_count']),
        'diagnostic/matched_query_class_accuracy':d['matched_query_class_correct']/max(1,d['matched_query_count']),
        'diagnostic/effective_Thing_queries':d['effective_Thing_queries']/n,
        'diagnostic/id_teacher_forced_accuracy':d['id_teacher_forced_correct']/max(1,d['id_teacher_forced_count']),
        'id/num_active_global_ids':len(model.memory.used)}
    scores={word+1:float(v.max()/v.sum().clamp_min(1e-8)) for word,v in model.memory.class_votes.items()}
    for name,positions in [('context',slice(0,n)),('novel',slice(n,n+c.novel_views))]:
        m=SegmentationMetrics();m.add(sem[positions],ids[positions],truth['semantic'][positions],truth['instance'][positions],scores,{})
        metrics=m.result()
        for key,source in [('miou','semantic_mIoU'),('pq','panoptic_PQ'),('ap50','AP50')]:rows['und/'+name+'_'+key]=metrics[source]
        pred,gt=rgb[:,positions],truth['rgb'][positions][None]
        rows['rec/'+name+'_psnr']=float((-10*(pred-gt).square().flatten(2).mean(-1).clamp_min(1e-12).log10()).mean())
        rows['rec/'+name+'_ssim']=float(1-2*ssim_loss(pred.flatten(0,1),gt.flatten(0,1)))
        fv=foreground_void(sem[positions],truth['semantic'][positions],truth['instance'][positions])
        rows['diagnostic/'+name+'_foreground_void_fraction']=fv['foreground_void_pixels']/max(1,fv['foreground_pixels'])
    if visual_directory is not None:
        from pathlib import Path
        import numpy as np
        from PIL import Image
        directory=Path(visual_directory);directory.mkdir(parents=True,exist_ok=True)
        for j in range(len(sem)):
            Image.fromarray((rgb[0,j].permute(1,2,0).cpu().numpy()*255).astype(np.uint8)).save(directory/f'{j}_rgb.png')
            np.savez_compressed(directory/f'{j}_labels.npz',semantic=sem[j].cpu().numpy(),instance=ids[j].cpu().numpy())
    model.reset();model.train(was_training);return rows
