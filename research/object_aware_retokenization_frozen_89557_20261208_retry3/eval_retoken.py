"""1860 RGB-only causal windows; GT labels enter scoring after model updates."""
from pathlib import Path
import os,sys,json,time,copy,gc,argparse,traceback,datetime
import numpy as np
import torch
import torch.distributed as dist
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
import experiment as base
from streamid.ome import ObjectMemoryExpansion,record_from_frame,decode_records
from streamid.rendering import global_channels
from train_retoken import load_model,seed
from streamid.data import sha
short_sequence=base.short_sequence
PERCEPTUAL=None
ORIGINAL_RGB_SCORES=base.rgb_scores

def rgb_scores(pred,gt):
    out=ORIGINAL_RGB_SCORES(pred,gt)
    with torch.autocast(pred.device.type,enabled=False):
        out['lpips']=PERCEPTUAL(pred.clamp(0,1).float()*2-1,gt.float()*2-1).flatten().cpu().tolist()
    return out

@torch.no_grad()
def final_views(model,poses,intrinsics,context,novel):
    # Reuse original camera convention, cache/RNG restoration and metric rules.
    original=base.rgb_scores;base.rgb_scores=rgb_scores
    # Original views initializes only PSNR/SSIM lists; extend in this local
    # adapter instead of changing the sealed historical experiment.
    from streamid.evaluation_cameras import auxiliary_camera_prediction,render_cameras_from_auxiliary
    from streamid.rendering import panoptic
    try:
        ordered=torch.cat((context,novel)).cuda();p,k=auxiliary_camera_prediction(model.backbone,ordered)
        camera,K,audit=render_cameras_from_auxiliary(torch.cat(poses),torch.cat(intrinsics),p,k,[0,1],[2,3,4,5],model.c.image_size,model.c.backbone_size)
        assert audit['scale']==1 and audit['repeated_Context_consistent'] and not audit['uses_GT']
        scene=model.scene();sem=[];ids=[];scores=dict(psnr=[],ssim=[],lpips=[])
        for start in range(0,6,2):
            out=model.renderer(scene['gaussians'],scene['channels'],camera[None,start:start+2],K[None,start:start+2])
            pred=panoptic(out['masks'][0],model.memory,model.c.id_slots,alpha=out['alpha'][0])
            sem.append(torch.where(pred['semantic']==255,0,pred['semantic']+1).cpu().numpy());ids.append(pred['instance'].cpu().numpy())
            for key,vals in rgb_scores(out['rgb'][0],ordered[start:start+2]).items():scores[key]+=vals
        return np.concatenate(sem),np.concatenate(ids),scores
    finally:base.rgb_scores=original

@torch.no_grad()
def evaluate_case(model,sequence,label,perceptual):
    global PERCEPTUAL
    PERCEPTUAL=perceptual
    seed();model.reset();model.eval()
    context=base.rgb(sequence['root'],sequence['context']);novel=base.rgb(sequence['root'],sequence['novel'])
    poses=[];intrinsics=[];sem=[];ids=[];online=dict(psnr=[],ssim=[],lpips=[]);frames=[];history_before=None
    for j,image in enumerate(context):
        previous=model.scene_records[:]
        frame=image[None].cuda();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        out=model.step(frame)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        total=sum(len(r['tokens']) for r in model.scene_records)
        allocated=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
        stats=copy.deepcopy(out['ome_stats'])
        objects=stats.pop('objects',[])
        audit_seconds=sum(x.get('coverage_audit_seconds',0) for x in objects)
        frames.append(dict(frame=j,frame_id=sequence['context'][j],cumulative_tokens=total,new_tokens=total-(frames[-1]['cumulative_tokens'] if frames else 0),gaussians=total*model.c.children,scene_storage_bytes=base.storage_bytes(model.scene_records),backbone_KV_bytes=model.backbone.cache_bytes(),step_seconds=elapsed,step_without_coverage_audit_seconds=max(0,elapsed-audit_seconds),coverage_audit_seconds=audit_seconds,peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,ome=stats,objects=objects,new_IDs=out['num_new_instances'],active_IDs=out['num_active_global_ids']))
        poses.append(out['geometry']['c2w'][0].clone());k=out['geometry']['intrinsics'][0].clone();k[...,:2,:]*=model.c.image_size/model.c.backbone_size;intrinsics.append(k)
        prediction=out['online_prediction'];sem.append(torch.where(prediction['semantic']==255,0,prediction['semantic']+1).cpu().numpy()[0]);ids.append(prediction['instance'].cpu().numpy()[0])
        for key,value in rgb_scores(out['online_render']['rgb'][0],frame).items():online[key]+=value
        if j==1 and model.ome.variant in ['R2','R3']:
            result=out
            classes=result['class_logits'][0,0].softmax(-1).argmax(-1)
            channels=global_channels(result['gaussian_membership'][0,0],classes,out['global_ids'],model.c.id_slots,out['valid_queries'])
            current=record_from_frame(result,0,channels,model.c.children,model.c.ome_median_iterations)
            reference,_,_=ObjectMemoryExpansion.append(model.ome,previous,current,model.reconstruction)
            full=decode_records(model.reconstruction,reference,model.c.children)
            # Historical frame0 at final time, before compression (full OME)
            # vs after retokenization. This branch is diagnostic only.
            rendered=model.renderer(full['gaussians'],full['channels'],poses[0][None],intrinsics[0][None])
            history_before=rgb_scores(rendered['rgb'][0],context[:1].cuda())
            del reference,full,rendered,current
        del out,frame,previous
    # Load GT only after scene formation; no GT geometry or GT camera is read.
    gtctx,gti=base.truth(sequence['root'],sequence['context']);gtn,gtni=base.truth(sequence['root'],sequence['novel'])
    s,i,scores=final_views(model,poses,intrinsics,context,novel)
    os_=np.stack(sem);oi=np.stack(ids)
    metrics=dict(online_context=base.metrics(os_,oi,gtctx,gti,online),final_context=base.metrics(s[:2],i[:2],gtctx,gti,{k:v[:2] for k,v in scores.items()}),novel=base.metrics(s[2:],i[2:],gtn,gtni,{k:v[2:] for k,v in scores.items()}),online_all=base.metrics(np.concatenate((os_,s[2:])),np.concatenate((oi,i[2:])),np.concatenate((gtctx,gtn)),np.concatenate((gti,gtni)),{k:online[k]+scores[k][2:] for k in scores}),final_all=base.metrics(s,i,np.concatenate((gtctx,gtn)),np.concatenate((gti,gtni)),scores))
    report=dict(status='COMPLETED',arm=label,sequence=sequence,frames=frames,metrics=metrics,history_before_compression=history_before,history_after_compression={k:v[:1] for k,v in scores.items()},hardware=torch.cuda.get_device_name(),new_training_updates=4172 if label.startswith(('R2','R3')) else 0,original_training_updates=0,original_modules_frozen=True)
    model.reset();gc.collect();torch.cuda.empty_cache()
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['R0','R1','R2','R3'],required=True);a=p.parse_args()
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(4)
    dist.init_process_group('gloo',timeout=datetime.timedelta(hours=4))
    directory=R/'evaluation'/a.arm;directory.mkdir(parents=True,exist_ok=True)
    try:
        complete=json.loads((R/'run'/a.arm/'COMPLETE.json').read_text());assert complete['status']=='COMPLETED' and complete['updates']==(0 if a.arm in ['R0','R1'] else 4172)
        model=load_model(a.arm,trained=a.arm in ['R2','R3']).eval().requires_grad_(False)
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
        labels=[a.arm]+(['R1_at_R2_weights','R3_at_R2_weights'] if a.arm=='R2' else [])
        # Warm each evaluated execution path equally before recording time.
        for label in labels:
            model.ome.variant='R1' if label=='R1_at_R2_weights' else ('R3' if label=='R3_at_R2_weights' else a.arm)
            evaluate_case(model,short_sequence(rank),label,perceptual)
        for index in range(rank,1860,world):
            seq=short_sequence(index);reports={}
            # Rotate order across windows to limit systematic timing-order bias.
            order=labels[index%len(labels):]+labels[:index%len(labels)]
            for label in order:
                path=directory/f'{index:05d}_{label}.json'
                if path.exists():
                    report=json.loads(path.read_text());assert report['sequence']==seq and report['arm']==label and report['status']=='COMPLETED'
                    reports[label]=report;continue
                model.ome.variant='R1' if label=='R1_at_R2_weights' else ('R3' if label=='R3_at_R2_weights' else a.arm)
                try:report=evaluate_case(model,seq,label,perceptual)
                except (OverflowError,torch.cuda.OutOfMemoryError) as e:
                    report=dict(status='CAPACITY_FAILURE',arm=label,sequence=seq,error=str(e),traceback=traceback.format_exc())
                    base.write(path,report);raise
                base.write(path,report);reports[label]=report
            if a.arm=='R2':
                x=reports['R2']['frames'][-1];y=reports['R1_at_R2_weights']['frames'][-1]
                if x['ome'].get('budget_difference',0)==0:assert x['cumulative_tokens']==y['cumulative_tokens']
        base.write(directory/f'COMPLETE_rank{rank}.json',dict(passed=True,rank=rank,world=world,arm=a.arm,cases=len(range(rank,1860,world)),labels=labels,source_seal=sha(R/'SOURCE_SHA256SUMS')))
        dist.barrier()
    except BaseException:
        base.write(directory/f'FAILED_rank{rank}.json',dict(traceback=traceback.format_exc()));raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()

if __name__=='__main__':main()
