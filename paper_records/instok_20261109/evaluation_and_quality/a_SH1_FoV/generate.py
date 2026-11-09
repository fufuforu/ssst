"""Frozen QPanchor1 export with the SAME GT camera contract as its training loss."""
from pathlib import Path
import sys,os,json,hashlib
BASE=Path(__file__).resolve().parent;ROOT=BASE/'code';sys.path.insert(0,str(ROOT))
from scripts.runtime_bootstrap import prepare_runtime
prepare_runtime(ROOT)
import torch
import torch.distributed as dist
from tokengs.models.instok_tokenonly import InstTokTokenOnly as AnchorQPUnposedGT
from tokengs.models.unified_superpoints import UnifiedQueryConfig
from tokengs.options import config_defaults
from scripts.native_joint4_support import task_state
from scripts.canonical_sam_cache import install_caches
from scripts.instok_tokenonly_data import build_batch
from scripts.verified_runtime_stage import load_run_config,sha
from scripts.unposed_gt_protocol import camera_audit,PROTOCOL
from scripts.eval_object_locus_frozen_vggt_posefree_v1 import _official_export_view
from scripts.export_object_locus_v3_set_official import write_official_pair
from scripts.evaluate_ssst_validation import save_rgb,save_depth
from scripts.scannet_data_snapshot import verify_job_snapshot

def main():
    from common import verify,read,write,ARTIFACT
    verify();run=BASE;cfg=load_run_config(run)
    smoke=sys.argv[1]=='smoke_generate';rank=int(os.environ.get('SLURM_ARRAY_TASK_ID','0'));world=4
    scope='smoke' if smoke else 'shard_%02d'%rank;root=ARTIFACT/scope/'fullK';root.mkdir(parents=True,exist_ok=False)
    if not smoke:assert read(BASE/'SMOKE_PASSED.json')['status']=='PASSED'
    payloads=ARTIFACT/scope/'payloads';payloads.mkdir()
    indices=[0,930,1859] if smoke else read(BASE/'SHARD_PLAN.json')['shards'][rank]['indices']
    cfg=load_run_config(run);assert cfg['physical_render']['units_per_meter']==.15;verify_job_snapshot(cfg)
    torch.cuda.set_device(0);device=torch.device('cuda',0);torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=Path(cfg['source_checkpoint']);assert sha(source)==cfg['source_sha256'];saved=torch.load(source,map_location='cpu',mmap=True,weights_only=False)
    assert saved['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172) and saved['meta']['code_sha']==cfg['code_sha'] and saved['meta']['camera_protocol']==PROTOCOL
    assert saved['meta']['cumulative_epochs']==cfg['cumulative_epochs'] and saved['meta']['context_views']==2
    opt=config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=6)
    from native_scannet.core import options as native_options
    model=AnchorQPUnposedGT(opt,config=UnifiedQueryConfig(**saved['meta']['config']),scene_scale_head=False,adaptation_config=cfg).to(device);target=task_state(model);assert set(target)==set(saved['model'])
    with torch.no_grad():
        for n,t in target.items():assert t.shape==saved['model'][n].shape and t.dtype==saved['model'][n].dtype;t.copy_(saved['model'][n])
    del saved;model.requires_grad_(False).eval();model._anchor_smoke=False;install_caches(model,cfg['readonly_frozen_cache'],cfg=cfg);versions={n:p._version for n,p in model.named_parameters()}
    localbase=BASE
    windows=json.loads((localbase/'cohort.json').read_text())['records'];refs={r['name']:r for r in json.loads((localbase/'reference_manifest.json').read_text())['records']};assert len(windows)==1860
    rows=[]
    with torch.no_grad():
        for i in indices:
            w=windows[i];batch=build_batch(opt,w,device,training=False);name=w['scene']+'_context'+'_'.join(map(str,w['context']));ref=refs[name]
            rgbsha=hashlib.sha256(batch['images_all'].float().cpu().contiguous().numpy().tobytes()).hexdigest();assert rgbsha==ref['input_rgb_sha256']
            pred=model.generate_unposed(batch['images_input'],batch['generation_intrinsics']);render=model.render_generated_gt(pred,batch)
            assert pred['scene_scale'].eq(1).all()
            g=model.physical_gaussians(pred).detach().float().cpu();assert g.shape==(1,262144,23) and torch.isfinite(g).all()
            payload=payloads/(str(i)+'.pt');tmp=payload.with_suffix('.tmp')
            torch.save(dict(index=i,name=name,g=g,cam_view=batch['cam_view_all'].float().cpu(),intrinsics=batch['intrinsics_all'].float().cpu(),frame_ids=batch['frame_ids'][0].cpu().tolist(),checkpoint_sha256=cfg['source_sha256']),tmp);tmp.replace(payload)
            del g
            assert model.core.reconstruction.vggt_encoder.last_context_views==2
            assert pred['anchor_point_indices'].unique().numel()==4096 and pred['anchor_point_indices'].max()<2*256*256
            assert torch.isfinite(render['images_pred']).all() and torch.isfinite(render['depths_pred']).all()
            write_official_pair(_official_export_view(render),batch,w,root/'all',target_frames='all');pair=root/'all'/name
            frames=batch['frame_ids'][0].cpu().tolist();assert frames==ref['frames']
            for sub in ['rgb','rgb_gt','depth','depth_gt']:(pair/sub).mkdir(exist_ok=True)
            for v,f in enumerate(frames):
                fn=w['scene']+'_'+str(f)+'.png';save_rgb(pair/'rgb'/fn,render['images_pred'][0,v]);save_rgb(pair/'rgb_gt'/fn,batch['images_all'][0,v])
                # Original PNG writer; inverse of the SAME scene gauge used for GT camera translations.
                save_depth(pair/'depth'/fn,render['depths_pred'][0,v]/.15);save_depth(pair/'depth_gt'/fn,batch['depth_gt_m_all'][0,v])
            hashes={sub:[[p.name,sha(p)] for p in sorted((pair/sub).glob('*.png'))] for sub in ['rgb_gt','depth_gt','context_seg_gt','target_seg_gt']};assert hashes==ref['hashes']
            camera=camera_audit(batch,pred['scene_scale'],model.scene_scale_head_enabled)
            rows.append(dict(index=i,payload_sha256=sha(payload),name=name,source_index=w['source_index'],frame_ids=frames,input_rgb_sha256=rgbsha,generation_frame_ids=batch['generation_frame_ids'][0].cpu().tolist(),generation_input_rgb_sha256=hashlib.sha256(batch['images_input'].float().cpu().contiguous().numpy().tobytes()).hexdigest(),GT_camera=camera,GT_render_cam_view=batch['cam_view_all'][0].cpu().tolist(),GT_intrinsics=batch['intrinsics_all'][0].cpu().tolist(),empty_depth_views=[int(v) for v in range(6) if not (render['depths_pred'][0,v]>0).any()],hashes=hashes))
            (root/f'progress_rank{rank:02d}.json').write_text(json.dumps(dict(completed=len(rows),total=len(windows[rank::world]),last=name)))
            if len(rows)%25==0:print(json.dumps(dict(rank=rank,completed=len(rows),last=name)),flush=True)
            del pred,render,batch
    assert all(not p.requires_grad and p.grad is None and p._version==versions[n] for n,p in model.named_parameters())
    write(ARTIFACT/scope/'GENERATION_COMPLETE.json',dict(status='PASSED',records=rows,windows=len(rows),parameter_updates=0,checkpoint_sha256=cfg['source_sha256']))
if __name__=='__main__':main()
