"""D-style continuation after completed InstTok numericfix epoch4, immutable export, official scoring."""
from pathlib import Path
import os,sys,json,subprocess,shutil,csv,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.verified_runtime_stage import load_run_config,sha,copy_verified
from scripts.b_continuation_pipeline import pack,extract,publish_bytes
from scripts.persistent_eval_workspace import workspace_root
from scripts.qp_anchor_pipeline import make_novel,metric
PYTRAIN='/space/mawb/anaconda3/envs/tokengs/bin/python'
PYSCORE='/space/mawb/SIU3R/.venv_gpu_v4/bin/python'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):publish_bytes((json.dumps(v,indent=2,allow_nan=False)+'\n').encode(),p)

def validate(run,cfg):
    receipt=read(run/'train/TRAINING_COMPLETE.json');assert receipt['code_sha']==cfg['training_code_sha'] and receipt['status']=='PASSED' and receipt['full_updates']==4172 and receipt['camera_protocol']==cfg['camera_protocol']
    assert receipt['cumulative_epochs']==8 and receipt['cumulative_updates']==8344
    assert receipt['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    assert receipt['world_size']==4 and receipt['global_batch']==8 and receipt['gradient_accumulation_steps']==2
    optimizer=read(run/'train/OPTIMIZER_ENDPOINT_AUDIT.json');assert optimizer['status']=='PASSED' and optimizer['finite']
    for rank in range(4):
        a=read(run/f'train/UPDATE_AUDIT_rank{rank:02d}.json');f=read(run/f'train/FROZEN_ENDPOINT_rank{rank:02d}.json')
        assert a['DDP_replicas_equal'] and all(a['required_changed'].values()) and f['contents_equal'] and f['status']=='PASSED'
        assert a['all_parameter_sha256']==optimizer['all_parameter_sha256'] and f['parameter_updates']==0 and f['gradients_none']
        assert read(run/f'train/ISOLATION_rank{rank:02d}.json')['status']=='PASSED'
        c=read(run/f'train/GT_CAMERA_CONTRACT_rank{rank:02d}.json');assert c['protocol']==cfg['camera_protocol'] and not c['GT_Context_pose_used_for_generation'] and not c['Target_pose_used_for_generation'] and not c['Target_RGB_used_for_generation'] and not c['GT_depth_used_for_generation'] and not c['GT_baseline_alignment']
    assert read(run/'train/OPTIMIZER_ENDPOINT_AUDIT.json')['reconstruction_steps']==4172

def export_run(run,cfg):
    validate(run,cfg);local=workspace_root(cfg,'export');lr=local/'GT';ev=lr/'eval';(ev/'evaluation').mkdir(parents=True)
    (lr/'configuration.json').write_text(json.dumps(cfg));subprocess.run([PYTRAIN,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=4','--','scripts/export_instok_D.py',str(run),str(ev/'evaluation')],cwd=ROOT,check=True)
    exp=read(ev/'evaluation/export_complete.json');assert exp['camera_protocol']==cfg['camera_protocol'] and len(exp['records'])==1860 and len({r['name'].split('_context')[0] for r in exp['records']})==312
    assert cfg['eval_context_views']==2 and exp['parameter_updates']==0
    assert all(len(r['generation_frame_ids'])==2 and r['generation_frame_ids']==r['frame_ids'][:2] for r in exp['records'])
    baseline=read(Path(cfg['parent_run'])/'eval/evaluation/export_complete.json')
    inputs={r['name']:(r['generation_frame_ids'],r['generation_input_rgb_sha256'],r['hashes']) for r in baseline['records']}
    assert len(inputs)==1860
    assert all((r['generation_frame_ids'],r['generation_input_rgb_sha256'],r['hashes'])==inputs[r['name']] for r in exp['records'])
    archive=local/'evaluation.tar';files=pack(lr,archive);h=sha(archive);name='InstTok_D_epoch8_eval2_'+h+'.tar';candidates=[str(Path(cfg['artifact_root'])/name),str(run/'archives'/name)]
    for dest in candidates:
        p=Path(dest);p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists();tmp=p.with_suffix('.partial');shutil.copyfile(archive,tmp);assert sha(tmp)==h;tmp.rename(p);p.chmod(0o444)
    for rel in ['evaluation/export_complete.json','evaluation/checkpoint_identity.json','evaluation/gt_reference_manifest.jsonl','FINAL_CHECKPOINT_FROZEN.json']:publish_bytes((ev/rel).read_bytes(),run/'eval'/rel)
    write(run/'EXPORT_COMPLETE.json',dict(status='PASSED',sha256=h,candidates=candidates,windows=1860,scenes=312,files=len(files),camera_protocol=cfg['camera_protocol'],empty_depth_views=sum(len(r['empty_depth_views']) for r in exp['records']),checkpoint_sha256=read(ev/'FINAL_CHECKPOINT_FROZEN.json')['sha256']))
    write(local/'WORKSPACE_COMPLETE.json',dict(status='PASSED',retained=True))

def score_run(run,cfg):
    pin=read(run/'EXPORT_COMPLETE.json');assert pin['status']=='PASSED';local=workspace_root(cfg,'score');archive=local/'evaluation.tar';copy_verified(pin['candidates'],archive,pin['sha256']);lr=local/'GT';lr.mkdir();extract(archive,lr);ev=lr/'eval'
    (ev/'configuration.json').write_text(json.dumps(cfg));env={k:v for k,v in os.environ.items() if not k.startswith('SSST_RUNTIME_') and k!='SSST_LOCAL_CODE'}
    p=subprocess.run([PYSCORE,'scripts/score_dual_stream_v1.py','--run-root',str(ev)],cwd=ROOT,env=env)
    if p.returncode:
        for rel in ['evaluation/metrics_invalid.json','evaluation/siu3r_table1_invalid.csv','evaluation/all/results.json']:
            if (ev/rel).exists():publish_bytes((ev/rel).read_bytes(),run/'eval'/rel)
        write(run/'SCORING_FAILED.json',dict(status='FAILED',returncode=p.returncode,empty_depth_views=pin['empty_depth_views'],predictions_kept=True,no_samples_filtered=True,official_evaluator_unchanged=True))
        raise RuntimeError('Official scoring failed; available invalid metrics have been preserved')
    make_novel(ev,ev/'novel');subprocess.run([PYSCORE,'scripts/invoke_siu3r_official_evaluator.py','--eval-path',str(ev/'novel'),'--output',str(ev/'novel_metrics.json'),'--recon-only','--device','cuda:0'],cwd=ROOT,env=env,check=True)
    m=read(ev/'evaluation/metrics.json');assert m['status']=='OFFICIAL_VAL_SCORED' and m['windows']==1860 and not m['nonfinite_native_paths']
    current=metric(m['official_native_result']);old=cfg['reference_metrics'];result=dict(status='PASSED',recipe=cfg['recipe'],native=current,novel=read(ev/'novel_metrics.json'),reference_predicted_camera=old,delta_from_original_QPanchor1_epoch4={k:current[k]-old[k] for k in current},source_initialization_sha256=cfg['source_sha256'],checkpoint_sha256=pin['checkpoint_sha256'],camera_protocol=cfg['camera_protocol'],GT_provider_units_per_meter=.15,scene_units_per_meter=.15,Context_GT_camera_conditioned=False,scene_scale_head=cfg['scene_scale_head'],physical_render=cfg['physical_render'],training_updates=4172,training_epochs=4,cumulative_epochs=8,cumulative_updates=8344,token_count=4096,context_views=2,training_context_views=4,eval_context_views=2,training_run=cfg['training_run'],training_code_sha=cfg['training_code_sha'],windows=1860,scenes=312,quality_head=False,parameter_updates_during_export=0,caveat=cfg['comparison_caveat'])
    assert len(current)==11 and all(math.isfinite(v) for v in current.values())
    assert all(math.isfinite(v) for v in result['novel']['result'].values())
    result.update(geometry_preadaptation=read(Path(cfg['adaptation_receipt'])),geometry_protocol=cfg['geometry_protocol'],depth_median_normalization=False,caveat=cfg['comparison_caveat'])
    for rel in ['evaluation/metrics.json','evaluation/siu3r_table1.csv','evaluation/siu3r_table1.md','evaluation/comparison_to_old_C.csv','novel_metrics.json']:publish_bytes((ev/rel).read_bytes(),run/'eval'/rel)
    write(run/'RESULTS.json',result);write(run/'FORMAL_COMPLETE.json',dict(status='PASSED',windows=1860,scenes=312,archive_sha256=pin['sha256'],checkpoint_sha256=pin['checkpoint_sha256'],metrics_sha256=sha(run/'eval/evaluation/metrics.json')));write(local/'WORKSPACE_COMPLETE.json',dict(status='PASSED',retained=True))

def summarize(run,cfg):
    assert read(run/'FORMAL_COMPLETE.json')['status']=='PASSED'
    current=read(run/'RESULTS.json');results={'InstTok_D4096_train4_eval2_epoch8':current};missing={}
    for name,path in cfg['comparison_sources'].items():
        root=Path(path)
        if not (root/'FORMAL_COMPLETE.json').exists():missing[name]='No formal completion receipt; do not substitute partial metrics';continue
        old=read(root/'RESULTS.json');assert old['status']=='PASSED' and len(old['native'])==11
        results[name]=old
    assert all(len(r['native'])==11 for r in results.values())
    write(run/'COMPARISON.json',dict(status='PASSED',results=results,unavailable=missing,not_a_pure_token_or_view_ablation=True,caveat=cfg['comparison_caveat']))
    keys=list(current['native']);rows=['# InstTok D-style4096token train4/eval2 epoch8 comparison','','|model|'+'|'.join(keys)+'|','|---|'+'---:|'*len(keys)]
    with (run/'COMPARISON.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=['model']+keys);w.writeheader()
        for name,r in results.items():w.writerow(dict(model=name,**r['native']));rows.append('|'+name+'|'+'|'.join(f'{r["native"][k]:.6f}' for k in keys)+'|')
    rows+=['',cfg['comparison_caveat'],'','D changes tokens, context views and training budget together; both current arms reuse the same StageA Omega.']
    publish_bytes(('\n'.join(rows)+'\n').encode(),run/'COMPARISON.md')
    write(run/'SUMMARY_COMPLETE.json',dict(status='PASSED',models=list(results),unavailable=missing))

if __name__=='__main__':
    run=Path(sys.argv[1]);mode=sys.argv[2];cfg=load_run_config(run)
    if mode=='bind':
        from scripts.instok_D_support import bind_source
        write(run.parent/'SOURCE_BINDING_REPORT.json',bind_source(run,cfg))
    elif mode=='export':export_run(run,cfg)
    elif mode=='score':score_run(run,cfg)
    elif mode=='summary':summarize(run,cfg)
    else:raise ValueError(mode)
