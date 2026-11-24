"""Immutable RCGG run derived from the verified A2 fresh4 source."""
import ast,hashlib,json,shutil,subprocess
from pathlib import Path
from rcgg.model import DEFAULTS
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/RCGG_4096x16_KNN8_T025_4ep'
BASE=ROOT/'experiments/stage_a_20261123_v1/A2'
RECOVER=ROOT/'experiments/stage_a_export_recovery_20261124_v1/A2'
PY='/space/mawb/anaconda3/envs/tokengs/bin/python'

def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def main():
    assert not RUN.exists(),'Never overwrite or duplicate a run'
    cfg0=read(BASE/'B1/configuration.json');receipt=read(BASE/'B1/train/TRAINING_COMPLETE.json')
    assert receipt['status']=='PASSED' and receipt['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    scores=read(RECOVER/'B1/siu3r/RESULTS.json');assert scores['training_epochs']==4 and scores['checkpoint_sha256']=='2eb83d98a12779bd763a99d632043f92f09c1d79c929cd8ad7211b90aba530fe'
    assert sha(BASE/'B1/train/checkpoint_final_live.pt')==scores['checkpoint_sha256']
    assert sha(Path(cfg0['source_checkpoint']))==cfg0['source_sha256']
    subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=BASE,stdout=subprocess.DEVNULL,check=True)
    RUN.mkdir();(RUN/'reports/LOGS').mkdir(parents=True)
    shutil.copytree(BASE/'source',RUN/'source',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'rcgg',RUN/'source/rcgg',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'stagea_gain',RUN/'source/stagea_gain',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'stagea/local_probe.py',RUN/'source/stagea/local_probe.py')
    (RUN/'model_code').symlink_to(BASE/'model_code',target_is_directory=True)
    # Original dependency is immutable and checked at every job bootstrap.
    stage=RUN/'siu3r_protocol';stage.mkdir()
    for p in (RECOVER/'siu3r_protocol').glob('*.py'):shutil.copy2(p,stage/p.name)
    cfg=dict(cfg0);arm=RUN/'B1';arm.mkdir()
    for folder in ['train','smoke','pilot/smoke','tensorboard','smoke_tensorboard','pilot/smoke_tensorboard']:(arm/folder).mkdir(parents=True)
    cfg.update(run_root=str(arm),training_root=str(arm/'train'),evaluation_checkpoint=str(arm/'train/checkpoint_final_live.pt'),artifact_root=str(RUN),report_directory=str(RUN/'reports'),
        architecture='RCGG_4096x16_KNN8_T025_4ep',experiment_id='RCGG_4096x16_KNN8_T025_4ep',recipe='A2 exact fresh4 initialization and training + RCGG only',responsibility_conditioning=DEFAULTS,
        tensorboard_alias='RCGG_4096x16_KNN8_T025_4ep',reference_B1_run=str(RECOVER/'B1'),reference_report=str(RECOVER/'reports'),
        source_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),baseline_checkpoint=str(BASE/'B1/train/checkpoint_final_live.pt'),baseline_checkpoint_sha256=scores['checkpoint_sha256'],
        dependencies='GPU correctness + original smoke5 + fresh32 pilot -> automatic formal submission only after gates -> fresh4172 -> export/score Full and residual-disabled -> Chinese report',
        comparison_caveat='One seed42; unchanged A2 source/initializer/transformer/loss/render; CPU exact cKDTree index lookup and original tensor distances. Residual-disabled is inference intervention, not independent trained ablation.')
    write(arm/'configuration.json',cfg)
    disabled=RUN/'B1_disabled';disabled.mkdir();(disabled/'train').symlink_to(arm/'train',target_is_directory=True)
    write(disabled/'configuration.json',dict(cfg,run_root=str(disabled),rcgg_residual_disabled=True))
    text=(RUN/'source/sprecon/train.py').read_text().replace('from sprecon.budget_variant import install, native_options','from sprecon.budget_variant import native_options\nfrom rcgg.model import install')
    text=text.replace('        loss.backward()','        loss.backward()\n        from rcgg.audit import training as rcgg_audit\n        rcgg_audit(model,update_index,limit)')
    text=text.replace("        if step<2:","        if step==0 and self.model._anchor_smoke:\n            from rcgg.audit import render_identity\n            render_identity(self.model,output['prediction'],batch)\n        if step<2:")
    (RUN/'source/sprecon/train.py').write_text(text)
    p=stage/'export_original.py';text=p.read_text().replace('from sprecon.budget_variant import install as install_sp, native_options','from sprecon.budget_variant import native_options\n    from rcgg.model import install as install_sp')
    needle="            assert torch.isfinite(render['images_pred']).all() and torch.isfinite(render['depths_pred']).all()"
    text=text.replace(needle,needle+"\n            if not cfg.get('rcgg_residual_disabled',False):\n                from rcgg.export_diagnostics import capture\n                capture(model,pred,batch,render,i,name,root)")
    text=text.replace('import torch\n','import torch,time\n')
    text=text.replace("            pred=model.generate_unposed(batch['images_input'],batch['intrinsics_all'][:,:2])","            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();generation_started=time.perf_counter()\n            pred=model.generate_unposed(batch['images_input'],batch['intrinsics_all'][:,:2])\n            torch.cuda.synchronize();generation_seconds=time.perf_counter()-generation_started;inference_peak_bytes=torch.cuda.max_memory_allocated()")
    text=text.replace('rows.append(dict(name=name,','rows.append(dict(generation_seconds=generation_seconds,inference_peak_bytes=inference_peak_bytes,name=name,')
    p.write_text(text)
    p=stage/'siu3r_protocol.py';p.write_text(p.read_text().replace("choices=['B1','B2']","choices=['B1','B1_disabled']"))
    (RUN/'tensorboard_comparison').mkdir();write(RUN/'tensorboard_comparison/CONFIGURATION.json',dict(paths={'B1':str(arm/'tensorboard'),'B1_disabled':str(arm/'tensorboard_disabled')}))
    write(RUN/'reports/B0_RESULTS.json',scores)
    write(RUN/'BASELINE_PROVENANCE.json',dict(configuration=str(BASE/'B1/configuration.json'),training=receipt,results=scores,initial_checkpoint=cfg['source_checkpoint'],initial_sha256=cfg['source_sha256'],trained_B0_loaded_for_B1=False,baseline_immutable_source_manifest_sha256=sha(BASE/'SOURCE_SHA256SUMS')))
    # Source and trained checkpoints are separately pinned; initial Adam is audited by original trainer.
    (RUN/'SOURCE_CHECKPOINT_SHA256').write_text(cfg['source_sha256']+'  '+cfg['source_checkpoint']+'\n')
    common=(BASE/'train.sh').read_text().split("trap 'rc=")[0].replace(str(BASE),str(RUN))
    # Keep the immutable original model dependency path; source package path is new.
    common=common.replace('export SP_BASE_CODE='+str(RUN)+'/model_code','export SP_BASE_CODE='+str(BASE)+'/model_code')
    common+=f'(cd {BASE} && sha256sum --check SOURCE_SHA256SUMS)\n'
    snapshot=f'{PY} {BASE}/model_code/scripts/scannet_data_snapshot.py --manifest {cfg["dataset_snapshot_manifest"]} --sha256 {cfg["dataset_snapshot_sha256"]} --splits train val -- '
    worker=f'{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {arm}'
    smoke=snapshot+f'bash {RUN}/smoke_worker.sh'
    (RUN/'smoke_worker.sh').write_text('#!/bin/bash\nset -euo pipefail\n'+worker+' --smoke\n'+worker+' --pilot\n'+f'{PY} -m stagea.pilot_gate --arm {arm}\n'+f'{PY} -m rcgg.submit --run {RUN} --release\n')
    cmds=dict(smoke=smoke,train=snapshot+worker,export=snapshot+f'{PY} {stage}/siu3r_protocol.py --run {RUN} --stage export --arm B1 --source {stage}',score=f'{PY} {stage}/siu3r_protocol.py --run {RUN} --stage score --arm B1 --source {stage}',disabled_export=snapshot+f'{PY} {stage}/siu3r_protocol.py --run {RUN} --stage export --arm B1_disabled --source {stage}',disabled_score=f'{PY} {stage}/siu3r_protocol.py --run {RUN} --stage score --arm B1_disabled --source {stage}',report=f'{PY} -m rcgg.report --run {RUN}')
    for mode,cmd in cmds.items():
        gpu=8 if mode in ['smoke','train'] else 4 if mode.endswith('export') else 1 if mode.endswith('score') else 0
        header=f'''#!/bin/bash
#SBATCH --job-name=RCGG_{mode}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={32 if gpu==8 else 16 if gpu==4 else 8}
#SBATCH --mem={240 if gpu==8 else 128 if gpu==4 else 64}G
#SBATCH --partition=3090,4090,a6000
#SBATCH --time={4 if mode=='smoke' else 96 if mode=='train' else 24 if gpu else 2}:00:00
#SBATCH --no-requeue
#SBATCH --output={RUN}/reports/LOGS/{mode}-%j.out
#SBATCH --error={RUN}/reports/LOGS/{mode}-%j.err
'''
        if gpu:header+=f'#SBATCH --gres=gpu:{gpu}\n'
        (RUN/(mode+'.sbatch')).write_text(header+common+'exec '+cmd+'\n')
    for p in (RUN/'source').rglob('*.py'):ast.parse(p.read_text())
    for p in stage.glob('*.py'):ast.parse(p.read_text())
    for p in [*RUN.glob('*.sbatch'),RUN/'smoke_worker.sh']:subprocess.run(['bash','-n',str(p)],check=True)
    files=sorted([*(RUN/'source').rglob('*.py'),*stage.glob('*.py'),*RUN.glob('*.sbatch'),RUN/'smoke_worker.sh',arm/'configuration.json',disabled/'configuration.json',RUN/'SOURCE_CHECKPOINT_SHA256',RUN/'BASELINE_PROVENANCE.json',RUN/'tensorboard_comparison/CONFIGURATION.json'])
    (RUN/'SOURCE_SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(RUN))+'\n' for p in files))
    write(RUN/'PREPARED.json',dict(status='PREPARED_NOT_SUBMITTED',baseline='A2 4096x16 epoch4/4172',GPU_checks='PENDING',source_git_commit=cfg['source_git_commit'],formal_submission='only after GPU smoke/pilot gates'))
    print(RUN)
if __name__=='__main__':main()
