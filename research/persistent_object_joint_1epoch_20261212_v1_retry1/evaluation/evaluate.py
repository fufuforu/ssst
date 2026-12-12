"""1860 frozen SIU3R windows, Online and Final Scene scored independently."""
import argparse,datetime,json,os,sys,time,traceback,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'source'),str(ROOT)]
import numpy as np
import torch
import torch.distributed as dist
from loader import load_model
from data_adapter import read_sample
from streamid.rendering import panoptic
from streamid.evaluation_cameras import evaluation_render_cameras,CAMERA_PROTOCOL,GT_ALIGNED_PROTOCOL
from streamid.diagnostics import diagnose_frames,foreground_void
from selected_metrics import scope_metrics,aggregate
from rgb_metrics import RGBScorer


def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)


@torch.no_grad()
def render_sample(model,sample,device,camera_protocol=None):
    model.reset();frames=[model.step(sample['RGB'][j:j+1].to(device)) for j in sample['context_positions']]
    c=model.c;scene=model.scene();pc=torch.cat([f['geometry']['c2w'] for f in frames],1)[0]
    pk=torch.cat([f['geometry']['intrinsics'] for f in frames],1)[0].clone();pk[...,:2,:]*=c.image_size/c.backbone_size
    cameras,k,gauge=evaluation_render_cameras(model,frames,sample['RGB'].to(device),sample['context_positions'],sample['novel_positions'],camera_protocol,sample['GT_c2w'].to(device),sample['GT_K'].to(device))
    final=model.renderer(scene['gaussians'],scene['channels'],cameras[None],k[None])
    fp=panoptic(final['masks'][0],model.memory,c.id_slots,alpha=final['alpha'][0])
    online_rgb=final['rgb'][0].clone();online_sem=fp['semantic'].clone();online_ins=fp['instance'].clone()
    for t,j in enumerate(sample['context_positions']):
        online_rgb[j]=frames[t]['online_render']['rgb'][0,0]
        online_sem[j]=frames[t]['online_prediction']['semantic'][0]
        online_ins[j]=frames[t]['online_prediction']['instance'][0]
    native_sem=torch.from_numpy(sample['GT_sem'].astype(np.int64)).to(device)-1
    gtids=torch.from_numpy(sample['GT_ins'].astype(np.int64)).to(device)
    diagnostic=diagnose_frames(model,frames,native_sem[sample['context_positions']],gtids[sample['context_positions']])
    diagnostic['active_global_ids']=len(model.memory.used)
    diagnostic['camera_scale']=gauge['scale']
    diagnostic['camera_scene_unchanged']=int(gauge['scene_unchanged'])
    diagnostic['camera_GT_used']=int(gauge['uses_GT'])
    diagnostic['camera_repeated_Context_consistent']=int(gauge['repeated_Context_consistent'])
    if all('ome_stats' in f for f in frames):
        diagnostic['ome_matched_tokens']=sum(f['ome_stats']['matched_tokens'] for f in frames)
        diagnostic['ome_updated_history_tokens']=sum(f['ome_stats']['updated_history_tokens'] for f in frames)
        diagnostic['ome_final_scene_tokens']=scene['num_tokens']
        assert scene['num_tokens']==len(frames)*c.tokens_per_frame
    outputs={}
    for mode,rgb,sem,ids in [('online',online_rgb,online_sem,online_ins),('final_scene',final['rgb'][0],fp['semantic'],fp['instance'])]:
        void={}
        for scope,pos in [('context2',sample['context_positions']),('novel4',sample['novel_positions']),('all_target6',list(range(6)))]:
            void[scope]=foreground_void(sem[pos],native_sem[pos],gtids[pos])
        common=torch.where(sem==255,0,sem+1).cpu().numpy().astype(np.uint8)
        outputs[mode]=dict(rgb=rgb,semantic=common,instance=ids.cpu().numpy().astype(np.uint16),void=void)
    novel=sample['novel_positions'];assert np.array_equal(outputs['online']['semantic'][novel],outputs['final_scene']['semantic'][novel])
    assert torch.equal(online_rgb[novel],final['rgb'][0,novel])
    return outputs,diagnostic


def diagnostic_summary(records):
    keys=list(records[0]['diagnostic']);sums={k:sum(r['diagnostic'][k] for r in records) for k in keys}
    ratios={}
    for name,num,den in [('local_mask_iou','local_mask_iou_sum','local_mask_iou_count'),('matched_query_class_accuracy','matched_query_class_correct','matched_query_count'),
        ('effective_Thing_queries_per_frame','effective_Thing_queries','context_frames'),('id_teacher_forced_accuracy','id_teacher_forced_correct','id_teacher_forced_count'),
        ('id_teacher_forced_existing_accuracy','id_teacher_forced_existing_correct','id_teacher_forced_existing_count'),('id_teacher_forced_new_accuracy','id_teacher_forced_new_correct','id_teacher_forced_new_count')]:
        ratios[name]=sums[num]/sums[den] if sums[den] else None
    return dict(counts=sums,ratios=ratios,ID_accuracy_definition='GT-matched raw query features, teacher-forced history, each positive query counted; not free-running tracking accuracy')


def summarize(records,camera_protocol=CAMERA_PROTOCOL):
    bymode={}
    for mode in ['online','final_scene']:
        formatted=[dict(scopes=r['modes'][mode]['scopes']) for r in records]
        scopes=aggregate(formatted);assert scopes['all_target6']['objects']==7417
        for scope in scopes:
            fg=sum(r['modes'][mode]['void'][scope]['foreground_pixels'] for r in records)
            void=sum(r['modes'][mode]['void'][scope]['foreground_void_pixels'] for r in records)
            scopes[scope]['foreground_void_fraction']=void/fg if fg else None
        bymode[mode]=scopes
    return dict(status='COMPLETED',windows=1860,frames_per_mode=11160,training_updates=1043,new_evaluation_training_updates=0,
        by_rendering_mode=bymode,diagnostics=diagnostic_summary(records),protocol='user_selected_all6_approx_S2GS_protocol_v4',
        exact_S2GS_reproduction=False,novel_predictions_identical_between_modes=True,
        camera_protocol=camera_protocol,uses_target_RGB_for_camera=camera_protocol==CAMERA_PROTOCOL,uses_GT_cameras=camera_protocol==GT_ALIGNED_PROTOCOL)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--camera-protocol',choices=[CAMERA_PROTOCOL,GT_ALIGNED_PROTOCOL],default=CAMERA_PROTOCOL)
    parser.add_argument('--arm',choices=['A','B','C'],required=True)
    parser.add_argument('--run-name',default=None);args=parser.parse_args()
    run_name=args.run_name or ('run_'+args.arm if args.camera_protocol==CAMERA_PROTOCOL else 'run_'+args.arm+'_gt_aligned')
    if Path(run_name).name!=run_name:raise ValueError('run-name must be one directory name')
    output=ROOT/run_name;output.mkdir(exist_ok=True)

    torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0));index=None
    assert not (output/'COMPLETE.json').exists()
    try:
        torch.cuda.set_device(local);device=torch.device('cuda',local)
        if world>1:dist.init_process_group('gloo',timeout=datetime.timedelta(hours=6))
        model,receipt=load_model(device,arm=args.arm);write(output/f'CHECKPOINT_LOAD_rank{rank}.json',receipt);scorer=RGBScorer(device)
        indices=[];tick=time.time()
        for index in range(rank,1860,world):
            sample=read_sample(index);outputs,d=render_sample(model,sample,device,args.camera_protocol);modes={}
            for mode,out in outputs.items():
                sem,ids=out['semantic'],out['instance'];assert ids.max()<=model.c.id_slots
                assert not np.any((ids>0)&((sem<3)|(sem>20)))
                framescores=[scorer.frame(out['rgb'][j].float(),sample['RGB'][j].to(device),sample['row']['target_ids'][j]) for j in range(6)]
                scopes={}
                for scope,pos in [('context2',sample['context_positions']),('novel4',sample['novel_positions']),('all_target6',list(range(6)))]:
                    s=scope_metrics(sem[pos],ids[pos],sample['GT_sem'][pos],sample['GT_ins'][pos]);s['rgb_frames']=[framescores[j] for j in pos];scopes[scope]=s
                path=output/f'predictions/{mode}/{index:05d}.npz';path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists()
                np.savez_compressed(path,semantic=sem,instance=ids,target=np.array(sample['row']['target_ids']))
                modes[mode]=dict(scopes=scopes,void=out['void'],prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            record=dict(index=index,scan=sample['row']['scan'],diagnostic=d,modes=modes)
            write(output/f'records/{index:05d}.json',record);indices.append(index)
            if len(indices)==1:write(output/f'FIRST_FORWARD_rank{rank}.json',dict(passed=True,index=index,modes=['online','final_scene'],GPU=torch.cuda.get_device_name()))
            model.reset();del sample,outputs,record
        write(output/f'EXPORT_COMPLETE_rank{rank}.json',dict(indices=indices,seconds=time.time()-tick))
        if world>1:dist.barrier()
        if rank==0:
            coverage=[]
            for r in range(world):coverage+=json.loads((output/f'EXPORT_COMPLETE_rank{r}.json').read_text())['indices']
            assert sorted(coverage)==list(range(1860)) and len(coverage)==len(set(coverage))
            records=[json.loads((output/f'records/{i:05d}.json').read_text()) for i in range(1860)];summary=summarize(records,args.camera_protocol)
            summary.update(fixed_NEW_threshold=receipt['fixed_NEW_threshold'],threshold_fixed_before_training=True,post_training_calibration=False)
            write(output/'COMPLETE.json',summary)
            lines=['# A2 Query + Depth/History：v4指标 All6 / '+args.camera_protocol,'', '| 渲染方式 | 范围 | PSNR | SSIM | mIoU | T-mIoU | T-SR |','|---|---|---:|---:|---:|---:|---:|']
            for mode,scopes in summary['by_rendering_mode'].items():
                for scope,s in scopes.items():lines.append(f"| {mode} | {scope} | {s['psnr']:.4f} | {s['ssim']:.4f} | {100*s['mIoU']:.3f}% | {100*s['T_mIoU']:.3f}% | {100*s['T_SR']:.3f}% |")
            (output/'RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
        if world>1:dist.barrier()
    except Exception:write(output/f'FAILED_rank{rank}.json',dict(index=index,traceback=traceback.format_exc()));raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()
