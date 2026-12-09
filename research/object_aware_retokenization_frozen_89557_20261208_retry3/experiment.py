"""Frozen-weight inference experiment; all GT is confined to metric scoring."""
from pathlib import Path
import argparse,copy,gc,hashlib,io,json,os,random,sys,time,traceback
import numpy as np
import torch
from PIL import Image
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
GATE_ROOT=R/'run/gates'
from streamid.config import Config
from streamid.model import Model
from streamid.distilled_backbone import DistilledStreamVGGT
from streamid.rendering import Renderer,panoptic
from streamid.runtime import prepare_renderer
from streamid.admission import Admission,AdmissionConfig
from streamid.evaluation_cameras import auxiliary_camera_prediction,render_cameras_from_auxiliary
from selected_metrics import scope_metrics
from torchmetrics.functional.image import structural_similarity_index_measure


def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp')
    q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)


def seed():
    torch.manual_seed(42);np.random.seed(42);random.seed(42)


def load_model():
    seed();prepare_renderer();pin=json.loads((R/'OFFICIAL_WEIGHTS.json').read_text());ref=json.loads((R/'BASE_SOURCE.json').read_text())
    stat=Path(ref['checkpoint']).stat();frozen=json.loads((R/'FROZEN_CHECKPOINT_STAT.json').read_text())
    assert stat.st_size==frozen['size'] and stat.st_mtime_ns==frozen['mtime_ns'],'Frozen checkpoint changed after SHA256 audit'
    state=torch.load(ref['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    assert state['step']==4172 and state['world']==8 and state['official_sha256']==pin['sha256']
    c=Config(**state['config']);model=Model(c,DistilledStreamVGGT(pin['path'],pin['sha256'],c.backbone_size))
    expected={k for k in model.state_dict() if not k.startswith('backbone.teacher.')}
    assert set(state['model'])==expected
    missing=model.load_state_dict(state['model'],strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys)=={k for k in model.state_dict() if k.startswith('backbone.teacher.')}
    del state;model=model.cuda().eval().requires_grad_(False);model.renderer=Renderer(c.image_size)
    return model


AUDITS={}
def audited_image(root,folder,frame,suffix):
    root=Path(root);key=str(root)
    if key not in AUDITS:
        audit=Path('/space/mawb/streamvggt_2view_a2causal_siu3r1860_eval_20261204_v1/data_audit')/f'{root.name}.json'
        AUDITS[key]=json.loads(audit.read_text())['files']
    name=f'{folder}/{frame}.{suffix}';data=(root/name).read_bytes();expected=AUDITS[key][name]
    assert len(data)==expected['size'] and hashlib.sha256(data).hexdigest()==expected['sha256'],str(root/name)
    return Image.open(io.BytesIO(data))


def rgb(root,frames):
    return torch.stack([torch.from_numpy(np.array(audited_image(root,'color',i,'jpg').convert('RGB')).copy()).permute(2,0,1).float()/255 for i in frames])


def truth(root,frames):
    # No GT depth, poses or K are loaded anywhere in the experiment runner.
    sem=[];ids=[]
    for i in frames:
        a=np.array(audited_image(root,'panoptic',i,'png')).astype(np.int64)
        value=a[...,0]+256*a[...,1]+65536*a[...,2] if a.ndim==3 else a
        sem.append(value//1000);ids.append(value%1000)
    return np.stack(sem),np.stack(ids)


def rgb_scores(pred,gt):
    pred=pred.clamp(0,1);mse=(pred-gt).square().flatten(1).mean(-1).clamp_min(1e-12)
    return dict(psnr=(-10*mse.log10()).cpu().tolist(),ssim=[float(structural_similarity_index_measure(x[None],y[None],data_range=1.)) for x,y in zip(pred,gt)])


def metrics(pred_sem,pred_ids,gt_sem,gt_ids,colors):
    s=scope_metrics(pred_sem,pred_ids,gt_sem,gt_ids);s['rgb']=colors
    return s


def storage_bytes(records):return sum(v.numel()*v.element_size() for row in records for v in row.values())


@torch.no_grad()
def views(model,poses,intrinsics,images,novel):
    # Preserve the live streaming cache; evaluation's convenience wrapper resets
    # the cache and therefore cannot be called in the middle of a long stream.
    pc=torch.cat(poses);pk=torch.cat(intrinsics)
    ordered=torch.cat((images,novel)).cuda()
    p,k=auxiliary_camera_prediction(model.backbone,ordered)
    n=len(images)
    camera,K,audit=render_cameras_from_auxiliary(pc,pk,p,k,list(range(n)),list(range(n,n+len(novel))),model.c.image_size,model.c.backbone_size)
    assert audit['scale']==1 and audit['repeated_Context_consistent'] and not audit['uses_GT']
    scene=model.scene();sem=[];ids=[];scores=dict(psnr=[],ssim=[])
    # Chunk view outputs, never drop GS. This bounds semantic raster workspace.
    for start in range(0,len(camera),2):
        end=min(start+2,len(camera));render=model.renderer(scene['gaussians'],scene['channels'],camera[None,start:end],K[None,start:end])
        pred=panoptic(render['masks'][0],model.memory,model.c.id_slots,alpha=render['alpha'][0])
        ps=torch.where(pred['semantic']==255,0,pred['semantic']+1)
        sem.append(ps.cpu().numpy());ids.append(pred['instance'].cpu().numpy())
        s=rgb_scores(render['rgb'][0],ordered[start:end])
        for key in scores:scores[key]+=s[key]
        del render,pred
    return np.concatenate(sem),np.concatenate(ids),scores


def configs(thresholds):
    result=[('all',0.)]
    for t in thresholds:result.append(('error_after',t))
    for t in thresholds:
        for mode in ['random','geometry','error_before']:result.append((mode,t))
    return result


@torch.no_grad()
def run_sequence(model,sequence,mode,threshold,quotas,case_seed,prefixes,output):
    seed();model.admission=Admission(AdmissionConfig(mode=mode,threshold=threshold,seed=42+case_seed,diagnostic_before_after=mode in ['error_before','error_after']),quotas)
    model.reset();context=rgb(sequence['root'],sequence['context']);novel=rgb(sequence['root'],sequence['novel'])
    gtctx,gtids=truth(sequence['root'],sequence['context']);gtn,gtni=truth(sequence['root'],sequence['novel'])
    poses=[];intrinsics=[];online_sem=[];online_ids=[];online_rgb=dict(psnr=[],ssim=[]);rows=[];scores={}
    for j,image in enumerate(context):
        frame=image[None].cuda();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
        try:out=model.step(frame)
        except (OverflowError,torch.cuda.OutOfMemoryError) as exc:
            report=dict(status='CAPACITY_FAILURE',failure_type=type(exc).__name__,error=str(exc),frame=j,mode=mode,threshold=threshold,sequence=sequence,frames=rows,prefixes=scores,training_updates=0)
            write(output,report);model.reset();gc.collect();torch.cuda.empty_cache();return report
        torch.cuda.synchronize();elapsed=time.perf_counter()-begin
        scene_tokens=sum(len(r['tokens']) for r in model.scene_records)
        row=dict(frame=j,frame_id=sequence['context'][j],new_tokens=out['ome_stats']['admitted_tokens'],cumulative_tokens=scene_tokens,gaussians=scene_tokens*model.c.children,scene_storage_bytes=storage_bytes(model.scene_records),backbone_KV_bytes=model.backbone.cache_bytes(),step_seconds=elapsed,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),ome=out['ome_stats'],new_IDs=out['num_new_instances'],active_IDs=out['num_active_global_ids'])
        assert row['cumulative_tokens']==sum(x['new_tokens'] for x in rows)+row['new_tokens']
        rows.append(row);poses.append(out['geometry']['c2w'][0].clone())
        k=out['geometry']['intrinsics'][0].clone();k[...,:2,:]*=model.c.image_size/model.c.backbone_size;intrinsics.append(k)
        sem=out['online_prediction']['semantic'];online_sem.append(torch.where(sem==255,0,sem+1).cpu().numpy()[0]);online_ids.append(out['online_prediction']['instance'].cpu().numpy()[0])
        c=rgb_scores(out['online_render']['rgb'][0],frame)
        for key in online_rgb:online_rgb[key]+=c[key]
        del out,frame
        if j+1 in prefixes:
            try:s,i,c=views(model,poses,intrinsics,context[:j+1],novel)
            except torch.cuda.OutOfMemoryError as exc:
                report=dict(status='CAPACITY_FAILURE',failure_type=type(exc).__name__,phase='prefix_evaluation',error=str(exc),frame=j,mode=mode,threshold=threshold,sequence=sequence,frames=rows,prefixes=scores,training_updates=0)
                write(output,report);model.reset();gc.collect();torch.cuda.empty_cache();return report
            n=j+1
            os=np.stack(online_sem);oi=np.stack(online_ids)
            scores[str(n)]=dict(
                online_context=metrics(os,oi,gtctx[:n],gtids[:n],copy.deepcopy(online_rgb)),
                final_context=metrics(s[:n],i[:n],gtctx[:n],gtids[:n],{k:v[:n] for k,v in c.items()}),
                novel=metrics(s[n:],i[n:],gtn,gtni,{k:v[n:] for k,v in c.items()}),
                online_all=metrics(np.concatenate((os,s[n:])),np.concatenate((oi,i[n:])),np.concatenate((gtctx[:n],gtn)),np.concatenate((gtids[:n],gtni)),{k:online_rgb[k]+c[k][n:] for k in c}),
                final_all=metrics(s,i,np.concatenate((gtctx[:n],gtn)),np.concatenate((gtids[:n],gtni)),c))
    report=dict(status='COMPLETED',sequence=sequence,mode=mode,threshold=threshold,frames=rows,prefixes=scores,training_updates=0,hardware=torch.cuda.get_device_name())
    write(output,report);model.reset();gc.collect();torch.cuda.empty_cache();return report


def gpu_gate(model,rank):
    stream=json.loads((R/'STREAMS.json').read_text())['streams'][rank%12]
    image=rgb(stream['root'],stream['context'][:3]).cuda();results=[]
    for controller in [None,Admission(AdmissionConfig(mode='all')),Admission(AdmissionConfig(mode='error_after',threshold=0))]:
        if hasattr(model,'admission'):del model.admission
        if controller is not None:model.admission=controller
        seed();model.reset();snap=[]
        for frame in image[:2]:
            out=model.step(frame[None]);scene=model.scene()
            snap.append(dict(gs=scene['gaussians'].cpu(),rgb=out['online_render']['rgb'].cpu(),semantic=out['online_prediction']['semantic'].cpu(),ids=out['online_prediction']['instance'].cpu(),tokens=scene['num_tokens']))
            del out,scene
        results.append(snap)
    for a,b,c in zip(*results):
        for key in ['gs','rgb','semantic','ids']:assert torch.equal(a[key],b[key]) and torch.equal(a[key],c[key]),key
        assert a['tokens']==b['tokens']==c['tokens']
    assert not any(p.requires_grad for p in model.parameters())
    assert all('tokens' not in x and 'gaussians' not in x for x in model.scene_frames)
    # Exercise nonzero admission and continue after an intermediate auxiliary
    # camera/evaluation traversal. Any cache/RNG corruption changes frame 3.
    continuation=[]
    for evaluate_prefix in [False,True]:
        model.admission=Admission(AdmissionConfig(mode='error_after',threshold=.75,diagnostic_before_after=True))
        seed();model.reset();poses=[];intrinsics=[]
        for j,frame in enumerate(image):
            out=model.step(frame[None]);poses.append(out['geometry']['c2w'][0].clone())
            k=out['geometry']['intrinsics'][0].clone();k[...,:2,:]*=model.c.image_size/model.c.backbone_size;intrinsics.append(k)
            if j and out['ome_stats']['admission_history_renders']:
                assert out['ome_stats']['admission_history_renders']==2
                assert out['ome_stats']['admission_projection_calls']==1
            if evaluate_prefix and j==1:
                views(model,poses,intrinsics,image[:2].cpu(),image[2:3].cpu())
            del out
        continuation.append(model.scene()['gaussians'].cpu())
    assert torch.equal(*continuation),'Intermediate evaluation corrupted streaming state'
    if hasattr(model,'admission'):del model.admission
    model.reset();del results;gc.collect();torch.cuda.empty_cache()
    write(GATE_ROOT/f'GPU_GATE_rank{rank}.json',dict(passed=True,GPU=torch.cuda.get_device_name(),strict_checkpoint_loaded=True,all_and_zero_threshold_bitwise_parity=True,identity_unchanged=True,nonzero_threshold_real_renderer=True,auxiliary_cache_continuation_bitwise_parity=True,training_updates=0))


def short_sequence(index):
    root=Path('/space/mawb/streamvggt_2view_a2causal_siu3r1860_eval_20261204_v1');pair=json.loads((root/'protocol/val_pair.json').read_text())[index]
    return dict(scene=pair['scan'],root=str(root/'dataset_snapshot/val'/pair['scan']),context=pair['context_ids'],novel=[x for x in pair['target_ids'] if x not in pair['context_ids']],source_index=index)


def run_group(model,sequence,index,kind,thresholds,prefixes):
    quotas={}
    for mode,t in configs(thresholds):
        path=R/'run'/kind/f'{index:05d}_{mode}_{t:g}.json'
        if path.exists():
            report=json.loads(path.read_text())
            assert report['mode']==mode and report['threshold']==t and report['sequence']==sequence,'Resume case metadata differs'
            assert report['status'] in ['COMPLETED','CAPACITY_FAILURE','REFERENCE_FAILED'],'Unrecognized resume status'
            if report['status']=='COMPLETED':
                assert len(report['frames'])==len(sequence['context']) and all(str(n) in report['prefixes'] for n in prefixes)
            if mode=='error_after' and report['status']=='COMPLETED':quotas[t]=[x['new_tokens'] for x in report['frames']]
            continue
        q=quotas.get(t) if mode in ['random','geometry','error_before'] else None
        if mode in ['random','geometry','error_before'] and q is None:
            write(path,dict(status='REFERENCE_FAILED',mode=mode,threshold=t,sequence=sequence));continue
        report=run_sequence(model,sequence,mode,t,q,index,prefixes,path)
        if mode=='error_after' and report['status']=='COMPLETED':quotas[t]=[x['new_tokens'] for x in report['frames']]


def main():
    global GATE_ROOT
    import torch.distributed as dist
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['gate','experiment'],required=True)
    parser.add_argument('--suite',choices=['long','short'],required=True);a=parser.parse_args()
    GATE_ROOT=R/'run/gates'/a.suite
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));torch.cuda.set_device(int(os.environ.get('LOCAL_RANK',0)));torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    if world>1:dist.init_process_group('gloo')
    try:
        model=load_model()
        if a.stage=='gate':gpu_gate(model,rank)
        else:
            assert all(json.loads((GATE_ROOT/f'GPU_GATE_rank{k}.json').read_text())['passed'] for k in range(world))
            streams=json.loads((R/'STREAMS.json').read_text())['streams']
            # Independent process from the gate: warm CUDA before arm timing.
            model.admission=Admission(AdmissionConfig(mode='all'));seed();model.reset()
            for frame in rgb(streams[rank%len(streams)]['root'],streams[rank%len(streams)]['context'][:2]).cuda():
                warm=model.step(frame[None]);del warm
            model.reset();gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
            if a.suite=='long':
                for i in range(rank,len(streams),world):run_group(model,streams[i],i,'long',[.25,.75,1.5],[2,8,16,32])
            # The established 1860-window All6 protocol is a separate short test.
            if a.suite=='short':
                for i in range(rank,1860,world):run_group(model,short_sequence(i),i,'short',[.75],[2])
        write(GATE_ROOT/f'{a.stage.upper()}_COMPLETE_rank{rank}.json',dict(passed=True,rank=rank,world=world,stage=a.stage,suite=a.suite,training_updates=0))
        if world>1:dist.barrier()
    except BaseException:
        write(GATE_ROOT/f'FAILED_{a.stage}_rank{rank}.json',dict(traceback=traceback.format_exc()));raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':raise RuntimeError('Historical metric helper only; use eval_retoken.py. No long-suite entry in this experiment.')
