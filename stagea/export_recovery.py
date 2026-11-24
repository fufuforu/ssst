"""Isolated export/score/report recovery from audited completed Stage A weights.

No training is submitted. Existing snapshots, failed exports and logs stay intact.
"""
from pathlib import Path
import argparse,ast,datetime,hashlib,json,shutil,subprocess
from sprecon.budget_variant import repair_exporter_import_order
ROOT=Path(__file__).resolve().parents[1]
PY='/space/mawb/anaconda3/envs/tokengs/bin/python'

def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def validate_training(original,cfg):
    # Exercise the very same receipt gate as the official export wrapper.
    tree=ast.parse((original/'model_code/scripts/instok_adapt_pipeline.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate')
    ns={'read':read};exec(compile(ast.Module(body=[fn],type_ignores=[]),'original_export_validate','exec'),ns)
    ns['validate'](original/'B1',cfg)
    receipt=read(original/'B1/train/TRAINING_COMPLETE.json')
    assert receipt['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    assert read(original/'B1/train/OPTIMIZER_ENDPOINT_AUDIT.json')['finite']
    for rank in range(8):
        a=read(original/f'B1/train/UPDATE_AUDIT_rank{rank:02d}.json');assert a['status']=='PASSED' and a['frozen_versions_equal']

def prepare(destination):
    destination=destination.resolve();destination.mkdir(exist_ok=False,parents=True)
    parent=ROOT/'experiments/stage_a_20261123_v1';manifest={}
    for label in ['A1','A2']:
        original=parent/label;cfg=read(original/'B1/configuration.json');validate_training(original,cfg)
        log=subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=original,capture_output=True,text=True,timeout=120)
        (destination/(label+'_ORIGINAL_SOURCE_VERIFY.log')).write_text(log.stdout+log.stderr);assert log.returncode==0
        run=destination/label;run.mkdir();(run/'reports/LOGS').mkdir(parents=True)
        shutil.copytree(original/'source',run/'source',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(ROOT/'sprecon/budget_variant.py',run/'source/sprecon/budget_variant.py')
        shutil.copy2(ROOT/'stagea/export_recovery.py',run/'source/stagea/export_recovery.py')
        # Original frozen model source and trained tensors remain shared read-only inputs.
        (run/'model_code').symlink_to(original/'model_code',target_is_directory=True)
        arm=run/'B1';arm.mkdir();(arm/'train').symlink_to(original/'B1/train',target_is_directory=True)
        stage=run/'siu3r_protocol';stage.mkdir()
        for p in (original/'siu3r_protocol').glob('*.py'):shutil.copy2(p,stage/p.name)
        exporter=stage/'export_original.py';exporter.write_text(repair_exporter_import_order(exporter.read_text()))
        # Only administrative paths differ from training; architecture/data/protocol stay exact.
        oldcfg=dict(cfg);cfg.update(run_root=str(arm),training_root=str(original/'B1/train'),evaluation_checkpoint=str(original/'B1/train/checkpoint_final_live.pt'),code_snapshot=str(original/'model_code'),report_directory=str(run/'reports'),artifact_root=str(run),evaluation_recovery_origin=str(original),evaluation_repair='Move native_options import before model constructor; no numerical/model change')
        write(arm/'configuration.json',cfg)
        immutable=[k for k in oldcfg if k not in {'run_root','training_root','evaluation_checkpoint','code_snapshot','report_directory','artifact_root'}]
        assert all(cfg[k]==oldcfg[k] for k in immutable)
        checkpoint=original/'B1/train/checkpoint_final_live.pt';digest=sha(checkpoint)
        (run/'CHECKPOINT_SHA256').write_text(digest+'  '+str(checkpoint)+'\n')
        (run/'tensorboard_comparison').mkdir();write(run/'tensorboard_comparison/CONFIGURATION.json',dict(paths={'B1':str(arm/'tensorboard')},aliases={oldcfg['tensorboard_alias']+'_eval_recovery':str(arm/'tensorboard')},epoch4_step=4172,training_tensorboard_unchanged=str(original/'B1/tensorboard')))
        (run/'tests').mkdir();shutil.copy2(ROOT/'tests/test_stage_a_export_recovery.py',run/'tests/test_stage_a_export_recovery.py')
        common=f'''set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCH_HOME=/space/mawb/.cache/torch
export SP_BASE_CODE={original}/model_code
export PYTHONPATH={run}/source:/space/mawb/.tb_deps
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export RG_SUPERVISED=6,12
export TMPDIR=/tmp/mawb_stageA_eval_recovery_${{SLURM_JOB_ID}}
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
unset SSST_RUNTIME_CONFIG SSST_RUNTIME_CONFIG_SHA256 SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
cd {run}
sha256sum --check SOURCE_SHA256SUMS
(cd {original} && sha256sum --check SOURCE_SHA256SUMS)
'''
        snapshot=f'{PY} {original}/model_code/scripts/scannet_data_snapshot.py --manifest {cfg["dataset_snapshot_manifest"]} --sha256 {cfg["dataset_snapshot_sha256"]} --splits val -- '
        commands={'export':snapshot+f'{PY} {stage}/siu3r_protocol.py --run {run} --stage export --arm B1 --source {stage}',
                  'score':f'{PY} {stage}/siu3r_protocol.py --run {run} --stage score --arm B1 --source {stage}',
                  'report':f'{PY} -m stagea.report --run {run}'}
        for mode,command in commands.items():
            gpu={'export':4,'score':1,'report':0}[mode]
            script=f'''#!/bin/bash
#SBATCH --job-name=StageA_{label}_{mode}_fix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={16 if mode=='export' else 8}
#SBATCH --mem={128 if mode=='export' else 48}G
#SBATCH --partition=3090,4090,a6000
#SBATCH --time={18 if mode=='export' else 12 if mode=='score' else 2}:00:00
#SBATCH --no-requeue
#SBATCH --output={run}/reports/LOGS/{mode}-%j.out
#SBATCH --error={run}/reports/LOGS/{mode}-%j.err
'''
            if gpu:script+=f'#SBATCH --gres=gpu:{gpu}\n'
            script+=common
            if mode=='export':script+='sha256sum --check CHECKPOINT_SHA256\n'
            script+='exec '+command+'\n'
            path=run/(mode+'.sbatch');path.write_text(script);subprocess.run(['bash','-n',str(path)],check=True)
        files=sorted([*run.joinpath('source').rglob('*.py'),*stage.glob('*.py'),*run.joinpath('tests').glob('*.py'),*run.glob('*.sbatch'),arm/'configuration.json',run/'tensorboard_comparison/CONFIGURATION.json',run/'CHECKPOINT_SHA256'])
        for p in files:
            if p.suffix=='.py':ast.parse(p.read_text())
        (run/'SOURCE_SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(run))+'\n' for p in files))
        subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=run,stdout=subprocess.DEVNULL,check=True)
        manifest[label]=dict(original_run=str(original),recovery_run=str(run),checkpoint=str(checkpoint),checkpoint_sha256=digest,training_receipts_validated=True,original_source_manifest_verified=True,config_immutable_fields_preserved=immutable,export_before_sha256=sha(original/'siu3r_protocol/export_original.py'),export_after_sha256=sha(exporter),model_source_symlink_read_only_by_convention=True,training_repeated=False)
        print(label,'sealed',flush=True)
    write(destination/'PREPARED.json',dict(status='PREPARED_NOT_SUBMITTED',arms=manifest,no_training_jobs=True))
    return destination

def submit(destination):
    destination=destination.resolve();assert not (destination/'SUBMITTED.json').exists()
    prepared=read(destination/'PREPARED.json');assert prepared['status']=='PREPARED_NOT_SUBMITTED'
    jobs={};write(destination/'SUBMISSION_PROGRESS.json',jobs)
    for arm in ['A1','A2']:
        jobs[arm]={}
        for mode in ['export','score','report']:
            cmd=['sbatch','--parsable']
            dependency=jobs[arm].get('export') if mode=='score' else jobs[arm].get('score') if mode=='report' else None
            if dependency:cmd+=['--dependency=afterok:'+dependency,'--kill-on-invalid-dep=yes']
            job=subprocess.check_output(cmd+[str(destination/arm/(mode+'.sbatch'))],text=True,timeout=30).strip().split(';')[0];assert job.isdigit()
            jobs[arm][mode]=job;write(destination/'SUBMISSION_PROGRESS.json',jobs)
    ids=','.join(job for arm in jobs.values() for job in arm.values())
    receipt=dict(time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),status='ACCEPTED_GPU_UNVERIFIED',jobs=jobs,resources={'export':'4GPU/128G/18h limit','score':'1GPU/48G/12h limit','report':'CPU/48G/2h limit'},training_repeated=False,polling_stopped=True)
    write(destination/'SUBMITTED.json',receipt)
    try:receipt['single_scheduler_check']=subprocess.check_output(['squeue','-j',ids,'-h','-o','%i|%j|%T|%P|%N|%b|%R'],text=True,timeout=20).splitlines()
    except Exception as e:receipt['single_scheduler_check_error']=str(e)
    write(destination/'SUBMITTED.json',receipt);print(json.dumps(receipt,indent=2))
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);p.add_argument('--submit',action='store_true');a=p.parse_args()
    if a.submit:submit(a.destination)
    else:prepare(a.destination)
