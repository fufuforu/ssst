"""Evaluate trained StreamID88791 on frozen SIU3R2-input/6-render pair windows."""
import argparse,datetime,hashlib,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'source'),str(ROOT)]
import numpy as np
import torch
import torch.distributed as dist
from streamid.config import Config
from streamid.distilled_backbone import DistilledStreamVGGT
from streamid.model import Model
from streamid.rendering import Renderer,panoptic
from streamid.runtime import prepare_renderer
from streamid.cameras import render_camera_gauge
from data_adapter import read_sample
from selected_metrics import scope_metrics,aggregate
from rgb_metrics import RGBScorer


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def load_model(device):
    settings=json.loads((ROOT/'CONFIG.json').read_text());training=Path(settings['training_root'])
    complete=json.loads((training/'run/COMPLETE.json').read_text())
    assert complete['status']=='COMPLETED' and complete['updates']==4172 and complete['world']==8
    native_validation=json.loads((training/'run/VALIDATION.json').read_text());assert native_validation['clips']==1625
    receipt=json.loads((training/'run/CHECKPOINT.json').read_text())
    assert receipt['step']==4172 and receipt['epoch']==4 and receipt['offset']==0 and receipt['world']==8
    path=Path(receipt['directory'])/'model.pt';st=path.stat()
    state=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    assert state['step']==4172 and state['epoch']==4 and state['offset']==0 and state['world']==8 and state['budget']==4172
    pin=json.loads((ROOT/'OFFICIAL_WEIGHTS.json').read_text());assert state['official_sha256']==pin['sha256']
    c=Config(**state['config']);assert c.context_views==2 and c.geometry_source=='depth_unprojected' and c.isolate_understanding
    if settings['variant']=='ome_update':assert c.ome_mode=='update'
    backbone=DistilledStreamVGGT(pin['path'],pin['sha256'],size=c.backbone_size)
    model=Model(c,backbone)
    expected={k for k in model.state_dict() if not k.startswith('backbone.teacher.')}
    assert set(state['model'])==expected,'Final checkpoint key schema differs from sealed evaluation source'
    missing=model.load_state_dict(state['model'],strict=False)
    teacher={k for k in model.state_dict() if k.startswith('backbone.teacher.')}
    assert not missing.unexpected_keys and set(missing.missing_keys)==teacher
    report=dict(passed=True,task_and_student_strict=True,teacher_pinned=True,task_key_count=len(expected),
        task_step=state['step'],task_epochs=state['epoch'],source_checkpoint=str(path),source_size=st.st_size,
        source_mtime_ns=st.st_mtime_ns,training_job=settings['training_job'],variant=settings['variant'],
        official_teacher_sha256=pin['sha256'],config=state['config'],new_training_updates=0)
    del state
    model=model.to(device).eval().requires_grad_(False)
    if str(device)!='cpu':prepare_renderer();model.renderer=Renderer(c.image_size)
    return model,report


@torch.no_grad()
def render_sample(model,sample,device):
    model.reset();frames=[]
    # Only two context RGBs enter the model. No GT instances or target RGB input.
    for j in sample['context_positions']:frames.append(model.step(sample['RGB'][j:j+1].to(device)))
    scene=model.scene();c=model.c
    predcameras=torch.cat([f['geometry']['c2w'] for f in frames],1)
    predk=torch.cat([f['geometry']['intrinsics'] for f in frames],1).clone();predk[...,:2,:]*=c.image_size/c.backbone_size
    truthcameras=sample['GT_c2w'].to(device)
    cameras,gauge=render_camera_gauge(predcameras[0],truthcameras[sample['context_positions']],truthcameras)
    k=sample['GT_K'].to(device)[None].repeat(6,1,1)
    # Same policy as 88791 native evaluation: predicted context cameras/K;
    # GT novel cameras mapped using context-only scale and first-pose gauge.
    for i,j in enumerate(sample['context_positions']):cameras[j]=predcameras[0,i];k[j]=predk[0,i]
    rendered=model.renderer(scene['gaussians'],scene['channels'],cameras[None],k[None])
    pred=panoptic(rendered['masks'][0],model.memory,c.id_slots,c.mask_threshold)
    sem=pred['semantic'].cpu().numpy();sem=np.where(sem==255,0,sem+1).astype(np.uint8)
    ids=pred['instance'].cpu().numpy().astype(np.uint16)
    assert not np.any((ids>0)&((sem<3)|(sem>20)))
    assert ids.max()<=c.id_slots
    details=dict(input_context_frames=2,active_global_ids=len(model.memory.used),gaussians=int(scene['gaussians'].shape[1]),
        inference_semantic_convention='native0..19/255 mapped to common1..20/0; predicted global identity unchanged',
        uses_GT_IDs_for_prediction=False,camera_gauge={k:(v.item() if torch.is_tensor(v) and v.numel()==1 else v.tolist() if torch.is_tensor(v) else v) for k,v in gauge.items()})
    return rendered['rgb'][0].float(),sem,ids,details


def summary_report(summary):
    settings=json.loads((ROOT/'CONFIG.json').read_text())
    lines=['# '+settings['variant']+'：SIU3R 2view / All6正式对比评测','',
        '2 Context输入、6 Target评分；1860个公开SIU3R原始窗口。无新训练；预测使用流式自由运行的全局ID。',
        'mIoU：18类Thing逐帧非空类；T-mIoU：类别有关、固定ID允许复用；T-SR：类别无关、固定ID允许复用。两个时序指标独立选ID。',
        '', '| 指标 | 本模型 | 公开SIU3R同协议 | S2GS表2SIU3R参考 |','|---|---:|---:|---:|']
    for k in ['PSNR','SSIM','mIoU','T_mIoU','T_SR']:
        vals=[summary['primary_five'][k],summary['public_SIU3R_same_protocol'][k],summary['S2GS_published_SIU3R_reference'][k]]
        factor=100 if k in ['mIoU','T_mIoU','T_SR'] else 1
        lines.append('| '+k+' | '+' | '.join('undefined' if x is None else f'{x*factor:.5f}' for x in vals)+' |')
    lines+=['', 'RGB主值为All6 float/fixed1，与此前公开SIU3R同口径；Context2/Novel4另见COMPLETE.json。历史raw-uint8辅助项越界会回绕，不能作为正式指标。',
        '此近似指标协议根据此前SIU3R诊断选定，S2GS作者实现尚未确认，不宣称精确复现。',
        '本模型训练与评测均为2个context；1860窗口清单与此前公开SIU3R及88791评测完全相同。',
        '相机保持StreamVGG原生策略：context使用预测相机及K；novel使用GT相机经context-only baseline scale和首相机坐标系变换；不使用target RGB/depth优化。',
        '模型ID上限由100 query适配为StreamVGG的256全局身份词表，所有预测Thing身份都参与，不用GT替换、不截断ID、不把每帧query序号当全局身份。',
        'GT可见>=1像素；所有GT Thing对象含单帧对象、未匹配计0；全图mask计IoU含GT void FP；固定预测ID可跨GT对象复用。',
        'mIoU中所有18类union均0的帧未定义并单独计数，因此有效帧数允许与SIU3R不同；时序GT对象分母应保持All6的7417。']
    (ROOT/'run/RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cpu-validate',action='store_true');args=parser.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0));index=None
    try:
        if args.cpu_validate:
            model,report=load_model('cpu');write(ROOT/'CPU_STRICT_MODEL_LOAD.json',report)
            for i in [0,930,1859]:
                sample=read_sample(i);assert sample['RGB'].shape==(6,3,256,256) and len(sample['context_positions'])==2
                # Actual native gauge accepts two context observations.
                gt=sample['GT_c2w'];_,g=render_camera_gauge(gt[sample['context_positions']],gt[sample['context_positions']],gt)
                assert abs(float(g['scale'])-1)<1e-6
            write(ROOT/'CPU_MODEL_DATA_VALIDATION.json',dict(passed=True,strict_final_4172=True,two_context_six_target=True,GT_label_convention=True,
                two_context_native_camera_gauge=True,checked_indices=[0,930,1859],GPU_forward_verified=False))
            print('PASS strict final task/student/teacher loading and 2context/6target adapter');return
        assert not (ROOT/'run/COMPLETE.json').exists(), 'Evaluation already complete'
        assert not (ROOT/f'run/progress_rank{rank}.jsonl').exists(), 'Refuse duplicate evaluation rank'
        metadata=json.loads((ROOT/'INPUT_METADATA_SHA256.json').read_text())
        for name,digest in metadata.items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, 'Input metadata changed: '+name
        torch.cuda.set_device(local);device=torch.device('cuda',local)
        if world>1:dist.init_process_group('gloo',timeout=datetime.timedelta(hours=6))
        model,report=load_model(device)
        if rank==0:
            digest=hashlib.sha256()
            with Path(report['source_checkpoint']).open('rb') as handle:
                for block in iter(lambda:handle.read(8*1024**2),b''):digest.update(block)
            report['source_checkpoint_sha256']=digest.hexdigest()
        write(ROOT/f'CHECKPOINT_LOAD_rank{rank}.json',report);scorer=RGBScorer(device)
        indices=[];tick=time.time()
        with (ROOT/f'run/progress_rank{rank}.jsonl').open('x') as log:
            for index in range(rank,1860,world):
                sample=read_sample(index);torch.cuda.reset_peak_memory_stats();start=time.time()
                rgb,sem,ids,details=render_sample(model,sample,device)
                assert torch.isfinite(rgb).all()
                frame_scores=[scorer.frame(rgb[j],sample['RGB'][j].to(device),sample['row']['target_ids'][j]) for j in range(6)]
                scopes={}
                for name,positions in [('context2',sample['context_positions']),('novel4',sample['novel_positions']),('all_target6',list(range(6)))]:
                    s=scope_metrics(sem[positions],ids[positions],sample['GT_sem'][positions],sample['GT_ins'][positions]);s['rgb_frames']=[frame_scores[j] for j in positions];scopes[name]=s
                path=ROOT/f'run/predictions/{index:05d}.npz';assert not path.exists()
                np.savez_compressed(path,semantic=sem,instance=ids,target=np.array(sample['row']['target_ids']))
                r=dict(index=index,scan=sample['row']['scan'],context=sample['row']['context_ids'],target=sample['row']['target_ids'],scopes=scopes,
                    prediction_file=str(path.relative_to(ROOT)),prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    seconds=time.time()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),**details)
                write(ROOT/f'run/records/{index:05d}.json',r)
                log.write(json.dumps({k:r[k] for k in ['index','seconds','peak_allocated_bytes']})+'\n');log.flush();indices.append(index)
                if len(indices)==1:write(ROOT/f'run/FIRST_FORWARD_rank{rank}.json',dict(passed=True,**{k:v for k,v in r.items() if k!='scopes'}))
                if index<4:
                    from PIL import Image
                    folder=ROOT/f'run/visuals/{index:05d}';folder.mkdir(exist_ok=True)
                    for j in [sample['context_positions'][0],sample['novel_positions'][0]]:
                        Image.fromarray((rgb[j].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8)).save(folder/f'{j}_rgb.png')
                model.reset();del sample,rgb,sem,ids,scopes,r
        write(ROOT/f'run/EXPORT_COMPLETE_rank{rank}.json',dict(indices=indices,seconds=time.time()-tick));del model;torch.cuda.empty_cache()
        if world>1:dist.barrier()
        if rank==0:
            coverage=[]
            for i in range(world):coverage+=json.loads((ROOT/f'run/EXPORT_COMPLETE_rank{i}.json').read_text())['indices']
            assert sorted(coverage)==list(range(1860)) and len(coverage)==len(set(coverage))
            assert len(list((ROOT/'run/records').glob('*.json')))==len(list((ROOT/'run/predictions').glob('*.npz')))==1860
            records=[json.loads((ROOT/f'run/records/{i:05d}.json').read_text()) for i in range(1860)];scopes=aggregate(records)
            assert scopes['all_target6']['objects']==7417
            ref=json.loads((ROOT/'protocol/SIU3R_SELECTED_RESULT.json').read_text());original=json.loads((ROOT/'protocol/SIU3R_ALL6_RGB.json').read_text())
            public=dict(PSNR=original['psnr'],SSIM=original['ssim'],**ref['selected_three'])
            primary={k:scopes['all_target6'][src] for k,src in [('PSNR','psnr'),('SSIM','ssim'),('mIoU','mIoU'),('T_mIoU','T_mIoU'),('T_SR','T_SR')]}
            settings=json.loads((ROOT/'CONFIG.json').read_text())
            summary=dict(status='COMPLETED',training_job=settings['training_job'],variant=settings['variant'],final_training_step=4172,windows=1860,frames=11160,new_training_updates=0,primary_scope='all_target6',
                primary_five=primary,by_scope=scopes,public_SIU3R_same_protocol=public,S2GS_published_SIU3R_reference=dict(PSNR=25.79,SSIM=.819,mIoU=.4783,T_mIoU=.4425,T_SR=.8507),
                exact_S2GS_reproduction=False,auxiliary_raw_uint8_metrics_valid=False,seconds=time.time()-tick,metric_protocol='user_selected_all6_approx_S2GS_protocol_v4',native_prediction_IDs=True)
            write(ROOT/'run/COMPLETE.json',summary);summary_report(summary)
        if world>1:dist.barrier()
    except Exception:
        write(ROOT/f'run/FAILED_rank{rank}.json',dict(index=index,traceback=traceback.format_exc()));raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()
