"""Seal two training arms and the no-training semantic256 evaluation baseline."""
from pathlib import Path
import ast,hashlib,json,shutil,subprocess
from stagea_next.transform import trainer,exporter,protocol
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'experiments/stage_a2_next_20261124_v1'
ORIGINAL=ROOT/'experiments/stage_a_20261123_v1/A2';RECOVER=ROOT/'experiments/stage_a_export_recovery_20261124_v1/A2'
PY='/space/mawb/anaconda3/envs/tokengs/bin/python'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def prepare():
 DEST.mkdir(exist_ok=True);assert not (DEST/'PREPARED.json').exists()
 prepared=read(ROOT/'experiments/stage_a_export_recovery_20261124_v1/PREPARED.json')['arms']['A2'];assert sha(Path(prepared['checkpoint']))==prepared['checkpoint_sha256']
 subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=ORIGINAL,stdout=subprocess.DEVNULL,check=True)
 cfg0=read(ORIGINAL/'B1/configuration.json');runs={}
 for name,continuation,wide,eval_only in [('baseline256_fresh4',False,False,True),('continue256_epoch8',True,False,False),('anchor1024_fresh4',False,True,False)]:
  run=DEST/name;run.mkdir(exist_ok=False);(run/'reports/LOGS').mkdir(parents=True);(run/'model_code').symlink_to(ORIGINAL/'model_code',target_is_directory=True)
  shutil.copytree(ORIGINAL/'source',run/'source',ignore=shutil.ignore_patterns('__pycache__'))
  shutil.copytree(ROOT/'stagea_next',run/'source/stagea_next',ignore=shutil.ignore_patterns('__pycache__'))
  # Local-package dependencies used by preparation/tests; source copies stay sealed.
  shutil.copy2(ROOT/'sprecon/budget_variant.py',run/'source/sprecon/budget_variant.py')
  cfg=dict(cfg0);arm=run/'B1';arm.mkdir()
  trained_source=continuation or eval_only
  source=Path(prepared['checkpoint']) if trained_source else Path(cfg0['source_checkpoint'])
  digest=prepared['checkpoint_sha256'] if trained_source else cfg0['source_sha256']
  epochs=8 if continuation else 4
  cfg.update(run_root=str(arm),training_root=str(arm/'train'),evaluation_checkpoint=str(arm/'train/checkpoint_final_live.pt'),code_snapshot=str(ORIGINAL/'model_code'),report_directory=str(run/'reports'),artifact_root=str(run),source_checkpoint=str(source),source_sha256=digest,source_epochs=4 if trained_source else 0,source_updates=4172 if trained_source else 0,epochs=4,updates=4172,full_updates=4172,cumulative_epochs=epochs,cumulative_updates=epochs*1043,continuation=continuation,eval_only=eval_only,understanding_variant='anchor1024' if wide else 'semantic256',understanding_width=1024 if wide else 256,experiment_id=name,architecture='A2_NEXT_'+name.upper(),recipe='historical fixed1e-5 AdamW restart finetune' if continuation else 'original A2 fresh4 plus wide anchor-query understanding' if wide else 'existing A2 fresh4 evaluation only',reference_B1_run=str(RECOVER/'B1'),reference_report=str(RECOVER/'reports'),full_baseline_run=str(DEST/'baseline256_fresh4'),smoke_offsets=[0,1,1042,3130,4171],tensorboard_alias='StageA2_'+name,training_recipe=dict(lr='fixed1e-5' if continuation else 'original1e-4warmupcosine',understanding_weight='fixed1' if continuation else 'original1043step ramp',optimizer='fresh ZeRO AdamW beta.9/.95 eps1e-8 matrixWD.05; no old moments loaded',world_size=8,global_batch=8),comparison_caveat='1024 + anchor reading change together; fresh4 comparison to original A2 fresh4, not an isolated width-only effect')
  if wide:cfg['required_update_parameters']=list(cfg['required_update_parameters'])+['core.panoptic.layers.L6.anchor_attention.O.weight','core.initializer.understanding.pool.projection.1.weight']
  write(arm/'configuration.json',cfg)
  if eval_only:(arm/'train').symlink_to(ORIGINAL/'B1/train',target_is_directory=True)
  else:
   for folder in ['train','smoke','pilot/smoke']:(arm/folder).mkdir(parents=True)
  (run/'source/sprecon/train.py').write_text(trainer((ORIGINAL/'source/sprecon/train.py').read_text()))
  stage=run/'siu3r_protocol';stage.mkdir();(stage/'export_original.py').write_text(exporter((RECOVER/'siu3r_protocol/export_original.py').read_text()));(stage/'siu3r_protocol.py').write_text(protocol((RECOVER/'siu3r_protocol/siu3r_protocol.py').read_text()))
  (run/'tensorboard_comparison').mkdir();write(run/'tensorboard_comparison/CONFIGURATION.json',dict(paths={'B1':str(arm/'tensorboard')},aliases={cfg['tensorboard_alias']:str(arm/'tensorboard')},epoch4_step=cfg['cumulative_updates']))
  # Replace historical epoch4 TB step by the actual cumulative checkpoint step.
  path=stage/'siu3r_protocol.py';text=path.read_text();text=text.replace(",4172)",",result.get('training_epochs',4)*1043)");text=text.replace("f'siu3r_epoch4/{split}_{key}'",'f"siu3r_epoch{result[\'training_epochs\']}/{split}_{key}"');path.write_text(text)
  (run/'SOURCE_CHECKPOINT_SHA256').write_text(digest+'  '+str(source)+'\n')
  common=f'''set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCH_HOME=/space/mawb/.cache/torch
export SP_BASE_CODE={ORIGINAL}/model_code
export PYTHONPATH={run}/source:/space/mawb/.tb_deps
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export RG_SUPERVISED=6,12
export TMPDIR=/tmp/mawb_stageA2_next_${{SLURM_JOB_ID}}
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
unset SSST_RUNTIME_CONFIG SSST_RUNTIME_CONFIG_SHA256 SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
cd {run}
sha256sum --check SOURCE_SHA256SUMS
(cd {ORIGINAL} && sha256sum --check SOURCE_SHA256SUMS)
'''
  snapshot=f'{PY} {ORIGINAL}/model_code/scripts/scannet_data_snapshot.py --manifest {cfg["dataset_snapshot_manifest"]} --sha256 {cfg["dataset_snapshot_sha256"]} --splits train val -- '
  worker=f'{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {arm}'
  cmds=dict(smoke=snapshot+worker+' --smoke',train=snapshot+f'bash {run}/train_worker.sh',export=snapshot+f'{PY} {stage}/siu3r_protocol.py --run {run} --stage export --arm B1 --source {stage}',score=f'{PY} {stage}/siu3r_protocol.py --run {run} --stage score --arm B1 --source {stage}',report=f'{PY} -m stagea_next.report --run {run}')
  (run/'train_worker.sh').write_text('#!/bin/bash\nset -euo pipefail\n'+worker+' --pilot\n'+f'{PY} -m stagea.pilot_gate --arm {arm}\n'+worker+'\n')
  for mode,cmd in cmds.items():
   if eval_only and mode in ['smoke','train']:continue
   gpu=8 if mode in ['smoke','train'] else 4 if mode=='export' else 1 if mode=='score' else 0
   partition='a6000' if wide and mode in ['smoke','train','export'] else '3090,4090,a6000'
   text=f'''#!/bin/bash
#SBATCH --job-name=A2N_{name}_{mode}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={32 if gpu==8 else 16 if gpu==4 else 8}
#SBATCH --mem={300 if gpu==8 and wide else 240 if gpu==8 else 192 if gpu==4 and wide else 128 if gpu==4 else 64}G
#SBATCH --partition={partition}
#SBATCH --time={2 if mode=='smoke' else 96 if mode=='train' else 24 if mode=='export' else 24 if mode=='score' else 2}:00:00
#SBATCH --no-requeue
#SBATCH --output={run}/reports/LOGS/{mode}-%j.out
#SBATCH --error={run}/reports/LOGS/{mode}-%j.err
'''
   if gpu:text+=f'#SBATCH --gres=gpu:{gpu}\n'
   text+=common
   if mode in ['smoke','train']:text+='sha256sum --check SOURCE_CHECKPOINT_SHA256\n'
   text+='exec '+cmd+'\n';path=run/(mode+'.sbatch');path.write_text(text);subprocess.run(['bash','-n',str(path)],check=True)
  subprocess.run(['bash','-n',str(run/'train_worker.sh')],check=True)
  files=sorted([*run.joinpath('source').rglob('*.py'),*stage.glob('*.py'),*run.glob('*.sbatch'),run/'train_worker.sh',arm/'configuration.json',run/'tensorboard_comparison/CONFIGURATION.json',run/'SOURCE_CHECKPOINT_SHA256'])
  for p in files:
   if p.suffix=='.py':ast.parse(p.read_text())
  (run/'SOURCE_SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(run))+'\n' for p in files));subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=run,stdout=subprocess.DEVNULL,check=True)
  runs[name]=dict(run=str(run),source=str(source),source_sha256=digest,source_epochs=cfg['source_epochs'],cumulative_epochs=epochs,eval_only=eval_only,variant=cfg['understanding_variant'],original_decoder_and_sp_budget_preserved=True)
  print(name,'sealed',flush=True)
 write(DEST/'PREPARED.json',dict(status='PREPARED_NOT_SUBMITTED',runs=runs,old_tasks_modified=False,source_training_repeated=False))
if __name__=='__main__':prepare()
