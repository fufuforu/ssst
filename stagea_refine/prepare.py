"""Freeze source/configs, patch only exporter hooks, and prepare complete dependent chains."""
import ast,shutil,subprocess
from stagea_refine.common import *

def replace(text,old,new):
 assert text.count(old)==1,(old,text.count(old));return text.replace(old,new)

def main():
 RUN.mkdir(exist_ok=False);cfg=read(BASE/'B1/configuration.json');assert sha(CHECKPOINT)==CHECKPOINT_SHA
 source=RUN/'source';source.mkdir()
 for name in ['sprecon','stagea_next']:
  shutil.copytree(BASE/'source'/name,source/name,ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copytree(ROOT/'stagea_refine',source/'stagea_refine',ignore=shutil.ignore_patterns('__pycache__'))
 tests=RUN/'tests';tests.mkdir();shutil.copy2(ROOT/'tests/test_a2_one_step_refine.py',tests/'test_a2_one_step_refine.py')
 from stagea_refine.network import Refiner
 import torch
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(20261124);r1=Refiner(False);torch.manual_seed(20261124);r2=Refiner(True)
 assert all(torch.equal(v,r2.state_dict()[k]) for k,v in r1.state_dict().items());count=sum(p.numel() for p in r1.parameters())
 write(RUN/'configuration.json',dict(experiment='A2 frozen epoch4; one-step Gaussian refinement',source_checkpoint=str(CHECKPOINT),source_checkpoint_sha256=CHECKPOINT_SHA,baseline_run=str(BASE),baseline_scoring_job=87343,source_epochs=4,source_updates=4172,tokens=4096,children=16,gaussians=65536,understanding_width=256,refine_steps=1,refiner_epochs=1,updates=1043,global_batch=8,world=4,accumulation=2,seed=20261124,data_epoch=4,lr=1e-4,warmup_updates=100,betas=[.9,.95],weight_decay_matrix=.05,clip_norm=1.,loss='L1 +.2*SSIM +.05*LPIPS(vgg) +visibility; same terminal reconstruction loss for both arms',trainable_parameters_per_arm=count,arms={'R0':'Reference A2 checkpoint and already scheduled evaluation; no training','R1':'Context observation+geometry, semantic slots zero','R2':'Identical architecture and initialization; predicted query/GS ownership and object pooled features enabled'},ordinary_still_computes_frozen_understanding_for_compute_match=True,update_attributes=['xyz','opacity','SH DC RGB'],fixed_attributes=['GS count','scales','rotation','higher order SH'],feature_mapping='Center projection with soft predicted-depth/alpha visibility; no claimed exact rasterizer attribution'))
 for arm in ['R1','R2']:
  root=RUN/arm;root.mkdir();(root/'B1').mkdir();(root/'reports/LOGS').mkdir(parents=True);(root/'model_code').symlink_to(ORIGINAL/'model_code',target_is_directory=True)
  acfg=dict(cfg,run_root=str(root/'B1'),report_directory=str(root/'reports'),artifact_root=str(root),refinement_arm=arm,refiner_epochs=1,refine_steps=1,frozen_base_checkpoint=str(CHECKPOINT))
  write(root/'B1/configuration.json',acfg)
  stage=root/'siu3r_protocol';stage.mkdir()
  text=(BASE/'siu3r_protocol/export_original.py').read_text()
  text=replace(text,"assert json.loads((run/'train/TRAINING_COMPLETE.json').read_text())['full_updates']==cfg['cumulative_updates']","assert json.loads((run.parent/'refiner_train/COMPLETE.json').read_text())['updates']==1043")
  text=replace(text,"source=run/'train/checkpoint_final_live.pt'",f"source=Path({str(CHECKPOINT)!r})")
  text=replace(text,"versions={n:p._version for n,p in model.named_parameters()}","from stagea_refine.runtime import attach\n    attach(model,run.parent)\n    versions={n:p._version for n,p in model.named_parameters()}")
  text=replace(text,"final=dict(status='PASSED',source=str(source),sha256=sha(source),parameter_updates_during_export=0)","final=dict(status='PASSED',source=str(run.parent/'refiner_train/checkpoint_final.pt'),sha256=sha(run.parent/'refiner_train/checkpoint_final.pt'),frozen_base_source=str(source),frozen_base_sha256=sha(source),parameter_updates_during_export=0,refine_steps=1)")
  ast.parse(text);(stage/'export_original.py').write_text(text);shutil.copy2(BASE/'siu3r_protocol/siu3r_protocol.py',stage/'siu3r_protocol.py')
  write(root/'tensorboard_comparison/CONFIGURATION.json',dict(paths={'B1':str(root/'tensorboard')}))
 logs=RUN/'logs';logs.mkdir()
 common=f'''set -euo pipefail
export A2_REFINE_REPO={ROOT} A2_REFINE_RUN={RUN}
export SP_BASE_CODE={ORIGINAL}/model_code
export PYTHONPATH={source}:/space/mawb/.tb_deps
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=/space/mawb/.cache/torch
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export RG_SUPERVISED=6,12
export TMPDIR=/tmp/mawb_a2_refine_${{SLURM_JOB_ID}}
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
unset SSST_RUNTIME_CONFIG SSST_RUNTIME_CONFIG_SHA256 SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
cd {RUN}
sha256sum --check SOURCE_SHA256SUMS
(cd {ORIGINAL} && sha256sum --check SOURCE_SHA256SUMS)
sha256sum --check BASE_CHECKPOINT_SHA256
'''
 snapshot=f"{PYTHON} {ORIGINAL}/model_code/scripts/scannet_data_snapshot.py --manifest {cfg['dataset_snapshot_manifest']} --sha256 {cfg['dataset_snapshot_sha256']} --splits train val -- "
 scripts=[]
 for arm in ['R1','R2']:
  for mode in ['smoke','train','export','score']:
   gpu=4 if mode!='score' else 1;hours=2 if mode=='smoke' else 24
   command=(f'{PYTHON} -m torch.distributed.run --standalone --nproc_per_node=4 -m stagea_refine.train --arm {arm}'+(' --smoke' if mode=='smoke' else '')) if mode in ['smoke','train'] else f'{PYTHON} -m stagea_refine.evaluate --arm {arm} --stage {mode}'
   if mode!='score':command=snapshot+command
   name=arm+'_'+mode;path=RUN/(name+'.sbatch');path.write_text(f'''#!/bin/bash
#SBATCH --job-name=A2Ref_{name}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={16 if gpu==4 else 8}
#SBATCH --mem={192 if gpu==4 else 64}G
#SBATCH --gres=gpu:{gpu}
#SBATCH --partition=3090,4090,a6000
#SBATCH --time={hours}:00:00
#SBATCH --no-requeue
#SBATCH --output={logs}/{name}-%j.out
#SBATCH --error={logs}/{name}-%j.err
'''+common+'exec '+command+'\n');scripts.append(path)
 report=RUN/'report.sbatch';report.write_text(f'''#!/bin/bash
#SBATCH --job-name=A2Ref_report
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=3090,4090,a6000
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output={logs}/report-%j.out
#SBATCH --error={logs}/report-%j.err
'''+common+f'exec {PYTHON} -m stagea_refine.report\n');scripts.append(report)
 for p in scripts:subprocess.run(['bash','-n',str(p)],check=True)
 for p in source.rglob('*.py'):ast.parse(p.read_text())
 (RUN/'BASE_CHECKPOINT_SHA256').write_text(CHECKPOINT_SHA+'  '+str(CHECKPOINT)+'\n')
 files=sorted([*source.rglob('*.py'),*tests.glob('*.py'),*RUN.glob('*.sbatch'),*RUN.glob('R?/siu3r_protocol/*.py'),*RUN.glob('R?/B1/configuration.json'),*RUN.glob('R?/tensorboard_comparison/CONFIGURATION.json'),RUN/'configuration.json',RUN/'BASE_CHECKPOINT_SHA256'])
 (RUN/'SOURCE_SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(RUN))+'\n' for p in files));subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=RUN,check=True,stdout=subprocess.DEVNULL)
 write(RUN/'PREPARED.json',dict(status='SEALED_NOT_SUBMITTED',source_checkpoint_verified=True,refiner_parameters=count,equal_structure_initialization_and_parameter_count=True,baseline_training_repeated=False,files=len(files)))
 print(json.dumps(read(RUN/'PREPARED.json')),flush=True)
if __name__=='__main__':main()
