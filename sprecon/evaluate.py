"""One evaluator for historical B0 and fresh B1/B2; raw metric depth, room paired statistics."""
from pathlib import Path
import argparse,csv,json,os,sys,time,types
import numpy as np
import torch
import torch.distributed as dist
from sprecon.model import install


def dump(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);p.add_argument('--arm',required=True);a=p.parse_args()
    cfg=json.loads((a.run/a.arm/'configuration.json').read_text());sys.path.insert(0,os.environ['SP_BASE_CODE'])
    from scripts.runtime_bootstrap import prepare_runtime
    prepare_runtime(Path(os.environ['SP_BASE_CODE']))
    from scripts.membership_geometry_sdpa import install as install_sdpa
    install_sdpa()
    from scripts.gs_quality_runtime import prepare_pinned_runtime
    prepare_pinned_runtime(Path(os.environ['SP_BASE_CODE']))
    from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted
    from tokengs.models.unified_superpoints import UnifiedQueryConfig
    from tokengs.options import config_defaults
    from scripts.native_joint4_support import task_state
    from scripts.resilient_esam_cache import install_caches
    from scripts.scannet_data_snapshot import verify_job_snapshot
    from gcad.data import read_context,read_supervision
    from skimage.metrics import structural_similarity
    verify_job_snapshot(cfg)
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(local);dist.init_process_group('nccl');device=torch.device('cuda',local)
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    opt=config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=6)
    model=AnchorQPInstTokAdapted(opt,config=UnifiedQueryConfig(**cfg['config']),scene_scale_head=False,adaptation_config=cfg).to(device)
    install(model,a.arm)
    checkpoint=Path(cfg['evaluation_checkpoint'])
    saved=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
    assert saved['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    target=task_state(model);assert set(target)==set(saved['model'])
    with torch.no_grad():
        for n,t in target.items():t.copy_(saved['model'][n])
    del saved
    model.requires_grad_(False).eval();model._anchor_smoke=False
    counts=install_caches(model,cfg['readonly_frozen_cache'])
    versions={n:p._version for n,p in model.named_parameters()}
    component_times={}
    for module,label in [(model.frozen_omega,'frozen_geometry_seconds'),(model.sam_proposals,'sam_preprocessing_seconds')]:
        original=module.forward
        def measured(*args,_fn=original,_label=label,**kwargs):
            torch.cuda.synchronize();tick=time.perf_counter();value=_fn(*args,**kwargs)
            torch.cuda.synchronize();component_times[_label]=time.perf_counter()-tick
            return value
        module.forward=measured
    native=model.core.reconstruction
    if a.arm!='B0':native.sp_initializer.profile=True
    if a.arm=='B2':native.sp_centers.profile=True
    import lpips
    perceptual=lpips.LPIPS(net='vgg',verbose=False).to(device).eval().requires_grad_(False)
    records=json.loads(Path(cfg['cohort']).read_text())['records'];assert len(records)==1860
    # Use verified node-local RGB/K/depth packs. Generation function only accepts Context RGB/K.
    data_root=os.environ['SSST_SCANNET_LOCAL_ROOT']
    rows=[];usage=[];timings=[]
    output=a.run/a.arm/'evaluation';output.mkdir(exist_ok=True)
    for i in range(rank,len(records),world):
        rec=records[i];name=rec['scene']+'_c'+'_'.join(map(str,rec['context']))
        component_times.clear()
        if a.arm!='B0':native.sp_initializer.timings.clear()
        if a.arm=='B2':native.sp_centers.timings.clear()
        context={k:v.to(device) for k,v in read_context(data_root,rec).items()}
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
        with torch.no_grad():pred=model.generate_unposed(context['rgb'],context['intrinsics'])
        torch.cuda.synchronize();seconds=time.perf_counter()-tick
        # GT targets are read strictly after generation.
        gt={k:v.to(device) for k,v in read_supervision(data_root,rec,True).items()}
        with torch.no_grad():
            result=model.metric_gs.render(model.physical_gaussians(pred),gt['cameras'],context['rgb'].new_zeros(3),gt['intrinsics'])
            rgb=result['images_pred'].clamp(0,1);depth=result['depths_pred']/.15
            lp=perceptual(rgb.flatten(0,1)*2-1,gt['rgb'].flatten(0,1)*2-1).flatten()
        for v in range(rgb.shape[1]):
            p,t=rgb[0,v],gt['rgb'][0,v];d=gt['depth_m'][0,v];error=depth[0,v]-d
            mask=torch.isfinite(d)&(d>0)&torch.isfinite(depth[0,v])
            rows.append(dict(arm=a.arm,room=rec['scene'].split('_')[0],scene=rec['scene'],window=name,frame=(rec['context']+rec['novel'])[v],split='context' if v<2 else 'novel',
                psnr=float(-10*(p-t).square().mean().clamp_min(1e-12).log10()),
                ssim=float(structural_similarity(p.cpu().numpy().transpose(1,2,0),t.cpu().numpy().transpose(1,2,0),channel_axis=2,data_range=1.)),
                lpips=float(lp[v]),depth_mae_m=float(error[mask].abs().mean()) if mask.any() else None,
                depth_rmse_m=float(error[mask].square().mean().sqrt()) if mask.any() else None))
        native=model.core.reconstruction
        timings.append(dict(window=name,total_generation_seconds=seconds,peak_allocated_bytes=torch.cuda.max_memory_allocated(),**component_times,token_initialization_seconds=sum(native.sp_initializer.timings) if a.arm!='B0' else None,local_center_generation_seconds=sum(native.sp_centers.timings) if a.arm=='B2' else None,preprocessing_policy='SAM included in total; read-only cache or frozen SAM fallback; stages synchronized for profiling'))
        if a.arm!='B0':
            item=dict(window=name,**native.sp_initializer.last)
            if a.arm=='B2':
                state=native.sp_centers.last;residual=state['residual'];support=state['support']
                item.update(fallback_fraction=float(state['fallback'].float().mean()),reliability=float(state['reliability'].mean()),
                    residual_mean=float(residual.norm(dim=-1).mean()),support_extent_mean=float((support-support.mean(2,keepdim=True)).norm(dim=-1).mean()),
                    child_extent_mean=float((state['centers']-state['centers'].mean(2,keepdim=True)).norm(dim=-1).mean()),
                    residual_bound_violations=int((residual.abs()>state['limit'][:,:,None,None]+1e-6).sum()),
                    collapsed_child_fraction=float(((state['centers']-state['centers'].mean(2,keepdim=True)).norm(dim=-1).mean(-1)<1e-3*native.anchor_seed['radius']).float().mean()),
                    residual_dominates_support_fraction=float((residual.norm(dim=-1).mean(-1)>(support-support.mean(2,keepdim=True)).norm(dim=-1).mean(-1)).float().mean()))
            usage.append(item)
        # Fixed first six windows, chosen before seeing metrics; real outputs only.
        if i<6:
            folder=output/'predictions';folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f'{name}.npz',rgb=rgb[0].cpu().numpy(),gt=gt['rgb'][0].cpu().numpy(),depth=depth[0,:,0].cpu().numpy(),gt_depth=gt['depth_m'][0,:,0].cpu().numpy())
            if a.arm!='B0':
                seed=native.anchor_seed
                payload=dict(points=pred['cloud']['points'].cpu(),labels=pred['cloud']['point_superpoint_ids'].cpu(),
                    anchors=seed['mu'].cpu()/4,owner=seed['sp_owner'].cpu(),plan=seed['plan'],gaussians=pred['gaussians'].cpu())
                if a.arm=='B2':payload['state']={k:v.cpu() for k,v in native.sp_centers.last.items()}
                # plan tensors must also be detached from GPU.
                payload['plan']={k:v.cpu() if torch.is_tensor(v) else v for k,v in payload['plan'].items()}
                torch.save(payload,folder/f'{name}_tokens.pt')
        del pred,result,context,gt,rgb,depth,lp
        native.anchor_seed=None;native.anchor_final=None
    assert all(p._version==versions[n] and p.grad is None for n,p in model.named_parameters())
    for suffix,data in [('metrics',rows),('usage',usage),('timing',timings)]:dump(output/f'{suffix}_rank{rank:02d}.json',data)
    dist.barrier()
    if rank==0:dump(output/'COMPLETE.json',dict(status='PASSED',windows=len(records),parameter_updates=0,checkpoint=str(checkpoint),raw_depth_no_alignment=True,precision='FP32 native decoder / BF16 frozen VGGT',cache=counts))
    dist.destroy_process_group()

if __name__=='__main__':main()
