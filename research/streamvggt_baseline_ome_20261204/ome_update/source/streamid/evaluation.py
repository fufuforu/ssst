"""Free-running predicted-ID metrics, plus a separately named Oracle-ID diagnosis."""
import time
from pathlib import Path
import torch
from .cameras import render_camera_gauge
from .identity import ObjectMemory
from .losses import frame_loss
from .metrics import SegmentationMetrics,IdentityMetrics
from .rendering import global_channels,panoptic
from .ome import record_from_frame,decode_records
from .training import ssim_loss


@torch.no_grad()
def evaluate(model,batch,perceptual=None,visual_directory=None):
    was_training=model.training;model.eval();model.reset();c=model.c
    truth=batch['supervision'];frames=[];times=[];n=c.context_views;novel_count=c.novel_views
    for image in batch['inputs']['images']:
        torch.cuda.synchronize();tick=time.perf_counter()
        frames.append(model.step(image[None]))
        torch.cuda.synchronize();times.append(time.perf_counter()-tick)
    scene=model.scene()
    cameras=torch.cat([f['geometry']['c2w'] for f in frames],1)
    target_cameras,gauge=render_camera_gauge(cameras[0],truth['c2w'][:n],truth['c2w'][n:])
    k=torch.cat([f['geometry']['intrinsics'] for f in frames],1).clone()
    k[...,:2,:]*=c.image_size/c.backbone_size
    target_k=torch.zeros((novel_count,3,3),device=k.device);vectors=truth['intrinsics'][n:]
    target_k[:,0,0]=vectors[:,0];target_k[:,1,1]=vectors[:,1]
    target_k[:,0,2]=vectors[:,2];target_k[:,1,2]=vectors[:,3];target_k[:,2,2]=1
    all_cameras=torch.cat((cameras,target_cameras[None]),1);all_k=torch.cat((k,target_k[None]),1)
    rendered=model.renderer(scene['gaussians'],scene['channels'],all_cameras,all_k)
    predicted=panoptic(rendered['masks'][0],model.memory,c.id_slots,c.mask_threshold)
    # Hold local predictions fixed; replay scene updates under Oracle ID routes.
    # With OME, this diagnosis changes both association and scene updates.
    oracle=ObjectMemory();oracle_channels=[];oracle_records=[];oracle_map={}
    switches=IdentityMetrics();local_dice=[]
    for t,frame in enumerate(frames):
        local=model.renderer(frame['gaussians'][:,0],frame['gaussian_membership'][:,0],cameras[:,t:t+1],k[:,t:t+1])
        matched=frame_loss(frame['class_logits'][0,0],local['masks'][0,0],truth['semantic'][t],truth['instance'][t],c,frame['query_valid'][0,0])
        if len(matched['rows']):
            valid_pixels=matched['gt']['valid']
            prediction=local['masks'][0,0,matched['rows']][:,valid_pixels]
            target=matched['gt']['masks'][matched['cols']][:,valid_pixels]
            local_dice.extend(((2*(prediction*target).sum(-1)+1)/(prediction.sum(-1)+target.sum(-1)+1)).tolist())
        p=frame['class_logits'][0,0].softmax(-1);confidence,classes=p.max(-1)
        active=frame['valid_queries'];things=active&(classes>=2)
        words=torch.full_like(classes,-1)
        for q in things.nonzero().flatten().tolist():
            iid=int(matched['matched_ids'][q])
            key=('gt',iid) if iid>0 else ('unmatched',t,q)
            if key not in oracle_map:oracle_map[key]=len(oracle_map)
            if oracle_map[key]>=c.id_slots:raise OverflowError('Oracle diagnostic requires larger ID dictionary')
            words[q]=oracle_map[key]
        distribution=p[:,:20].clone();distribution[:,:2]=0
        distribution/=distribution.sum(-1,keepdim=True).clamp_min(1e-8)
        oracle.append(frame['object_tokens'][0,0],words,things,distribution,confidence,t)
        oracle_channels.append(global_channels(frame['gaussian_membership'][0,0],classes,words,c.id_slots,active))
        record=record_from_frame(frame,0,oracle_channels[-1],c.children)
        oracle_records,_,_=model.ome.append(oracle_records,record)
        # Switches use accepted GT Hungarian matches, never query index changes.
        for q in matched['rows'].tolist():
            iid=int(matched['matched_ids'][q]);pid=int(frame['global_ids'][q])+1
            if iid<=0 or not bool(things[q]):continue
            mask=(truth['instance'][t]==iid)&(truth['semantic'][t]>=2)&(truth['semantic'][t]<20)
            predicted_mask=local['masks'][0,0,q]>c.mask_threshold
            iou=float((mask&predicted_mask).sum()/(mask|predicted_mask).sum().clamp_min(1))
            if iou<.5:continue
            if iid in switches.previous:
                switches.comparisons+=1;switches.switches+=int(switches.previous[iid]!=pid)
            switches.previous[iid]=pid
    oracle_scene=decode_records(model.reconstruction,oracle_records,c.children)
    oracle_render=model.renderer(oracle_scene['gaussians'],oracle_scene['channels'],all_cameras,all_k)
    oracle_prediction=panoptic(oracle_render['masks'][0],oracle,c.id_slots,c.mask_threshold)
    rows={'camera/render_only_scale':float(gauge['scale']),
            'camera/context_translation_relative_rmse':float(gauge['context_translation_relative_rmse']),
            'camera/context_translation_rmse':float(gauge['context_translation_rmse']),
            'camera/context_trajectory_cosine':float(gauge['context_trajectory_cosine']),
            'camera/legacy_signed_ls_scale':float(gauge['legacy_signed_ls_scale']),
            'camera/context_pose_direction_inconsistent':float(gauge['context_pose_direction_inconsistent']),
            'camera/context_rotation_error_degrees_mean':float(gauge['context_rotation_error_degrees_mean'])}
    scores={word+1:float(v.max()/v.sum().clamp_min(1e-8)) for word,v in model.memory.class_votes.items()}
    oracle_scores={word+1:float(v.max()/v.sum().clamp_min(1e-8)) for word,v in oracle.class_votes.items()}
    for scope,index in [('context',slice(0,n)),('novel',slice(n,n+novel_count))]:
        m=SegmentationMetrics();om=SegmentationMetrics()
        m.add(predicted['semantic'][index],predicted['instance'][index],truth['semantic'][index],truth['instance'][index],scores,{})
        om.add(oracle_prediction['semantic'][index],oracle_prediction['instance'][index],truth['semantic'][index],truth['instance'][index],oracle_scores,{})
        metric=m.result();oracle_metric=om.result()
        rows.update({f'und/{scope}_{key}':metric[source] for key,source in [('miou','semantic_mIoU'),('pq','panoptic_PQ'),('ap50','AP50')]})
        rows[f'diagnostic/oracle_id_{scope}_pq']=oracle_metric['panoptic_PQ']
        rows[f'diagnostic/oracle_id_{scope}_ap50']=oracle_metric['AP50']
        rgb=rendered['rgb'][:,index].clamp(0,1);gt=truth['rgb'][index][None]
        rows[f'rec/{scope}_psnr']=float((-10*(rgb-gt).square().flatten(2).mean(-1).clamp_min(1e-12).log10()).mean())
        rows[f'rec/{scope}_ssim']=float(1-2*ssim_loss(rgb.flatten(0,1),gt.flatten(0,1)))
        rows[f'rec/{scope}_lpips']=float(perceptual(rgb.flatten(0,1)*2-1,gt.flatten(0,1)*2-1).mean()) if perceptual is not None else None
    depth=rendered['depth'][0]/(.15*gauge['scale']);gt=truth['depth_m']
    valid=(gt>0)&torch.isfinite(gt)&torch.isfinite(depth)
    rows['rec/depth_absrel']=float(((depth[valid]-gt[valid]).abs()/gt[valid]).mean()) if valid.any() else None
    rows['rec/depth_rmse']=float((depth[valid]-gt[valid]).square().mean().sqrt()) if valid.any() else None
    rows.update({'id/id_switches':switches.switches,'id/num_active_global_ids':len(model.memory.used),
        'diagnostic/local_matched_mask_dice':sum(local_dice)/len(local_dice) if local_dice else None,
        'id/num_new_instances':sum(f['num_new_instances'] for f in frames),
        'id/num_valid_object_queries':sum(int(f['valid_queries'].sum()) for f in frames),
        'memory/num_reconstruction_tokens':scene['num_tokens'],'memory/num_gaussians':scene['gaussians'].shape[1],
        'memory/num_historical_object_tokens':sum(int(x.sum()) for x in model.memory.valid),
        'memory/kv_cache_size':model.backbone.cache_bytes(),'runtime/inference_frame_time':sum(times)/len(times)})
    if visual_directory is not None:save_visuals(visual_directory,rendered,predicted)
    # Release inference KV before the next parallel training step.
    model.reset();model.train(was_training)
    return rows


def save_visuals(directory,rendered,predicted):
    import numpy as np
    from PIL import Image
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    def color(ids):
        ids=ids.astype(np.int64);return np.stack(((ids*37)%255,(ids*97)%255,(ids*193)%255),-1).astype(np.uint8)
    for t in range(rendered['rgb'].shape[1]):
        rgb=rendered['rgb'][0,t].clamp(0,1).permute(1,2,0).cpu().numpy()
        Image.fromarray((rgb*255).astype(np.uint8)).save(directory/f'{t:02d}_rgb.png')
        depth=rendered['depth'][0,t,0].cpu().numpy();np.save(directory/f'{t:02d}_depth.npy',depth)
        normalized=(depth/(np.percentile(depth,95)+1e-8)).clip(0,1)
        Image.fromarray((normalized*255).astype(np.uint8)).save(directory/f'{t:02d}_depth.png')
        for name in ('semantic','instance','panoptic'):
            values=predicted[name][t].cpu().numpy();np.save(directory/f'{t:02d}_{name}.npy',values)
            Image.fromarray(color(np.where(values==255,0,values+1) if name=='semantic' else values)).save(directory/f'{t:02d}_{name}.png')
