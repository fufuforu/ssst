import ast,json,shutil,subprocess
from pathlib import Path
from stagea_gain.common import ROOT,STAGE,A0,RECOVER,sha,read,write,SPECS
REPAIR=ROOT/'experiments/stage_a_repairs_20261124_v1'
OLDGAIN=ROOT/'experiments/stage_a_token_gain_mechanisms_20261124_v1'
BASE=ROOT/'experiments/stage_a2_next_20261124_v1/baseline256_fresh4'
TARGETS={'continue':ROOT/'experiments/stage_a2_next_20261124_v1/continue256_epoch8','wide':ROOT/'experiments/stage_a2_anchor1024_a6000_node15_20261124_v2'}
PYTHON='/space/mawb/anaconda3/envs/tokengs/bin/python'

def main():
 REPAIR.mkdir(exist_ok=True);assert not (REPAIR/'PREPARED.json').exists();source=REPAIR/'source';source.mkdir()
 for package in ['stagea_gain','stagea_repair']:
  shutil.copytree(ROOT/package,source/package,ignore=shutil.ignore_patterns('__pycache__'))
 (source/'stagea_next').mkdir();shutil.copy2(ROOT/'stagea_next/__init__.py',source/'stagea_next/__init__.py');shutil.copy2(ROOT/'stagea_next/report.py',source/'stagea_next/report.py')
 shutil.copytree(STAGE/'A2/source/sprecon',source/'sprecon',ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copytree(STAGE/'A2/source/stagea',source/'stagea',ignore=shutil.ignore_patterns('__pycache__'));shutil.copy2(ROOT/'stagea/local_probe.py',source/'stagea/local_probe.py')
 # Faithful original A0 official-export package, distinct from its later local TTO package.
 shutil.copytree(A0.parent/'source/sprecon',REPAIR/'source_A0/sprecon',ignore=shutil.ignore_patterns('__pycache__'))
 gain=REPAIR/'gain';gain.mkdir();cfg=read(OLDGAIN/'configuration.json');cfg.update(repair_of=str(OLDGAIN),A0_cache_policy='No local A0 states used as measured GS; fresh exact original official runtime; legacy cache only audited',official_replay='All six views of all48 windows and all3 arms; thresholds unchanged: mean<.1,max<=3 uint8',separate_python_process_per_arm=True)
 write(gain/'configuration.json',cfg);(gain/'regions_full').symlink_to(OLDGAIN/'regions_full',target_is_directory=True)
 # Existing complete CPU geometry is historical only; no rerun or overwrite.
 write(REPAIR/'REUSED_COMPLETIONS.json',dict(regions=str(OLDGAIN/'regions_full/ANALYSIS_COMPLETE.json'),baseline_report=str(REPAIR/'reports/baseline/COMPLETE.json'),failed_GPU_directory_unchanged=True))
 logs=REPAIR/'logs';logs.mkdir()
 common=f'''set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCH_HOME=/space/mawb/.cache/torch
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export TMPDIR=/tmp/mawb_stageA_repair_${{SLURM_JOB_ID}}
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
unset SSST_RUNTIME_CONFIG SSST_RUNTIME_CONFIG_SHA256 SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
export STAGE_GAIN_REPO={ROOT} STAGE_GAIN_RUN={gain}
export PYTHONPATH={source}:/space/mawb/.tb_deps
cd {REPAIR}
sha256sum --check SOURCE_SHA256SUMS
'''
 scripts=[]
 def script(name,command,gpu=False,hours=2):
  p=REPAIR/(name+'.sbatch');p.write_text(f'''#!/bin/bash
#SBATCH --job-name=StageA_repair_{name}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem={96 if gpu else 64}G
#SBATCH --partition=3090,4090,a6000
#SBATCH --time={hours}:00:00
#SBATCH --no-requeue
#SBATCH --output={logs}/{name}-%j.out
#SBATCH --error={logs}/{name}-%j.err
'''+('#SBATCH --gres=gpu:1\n' if gpu else '')+common+command+'\n');subprocess.run(['bash','-n',str(p)],check=True);scripts.append(p)
 for name,run in TARGETS.items():script('report_'+name,f'exec {PYTHON} -m stagea_next.report --run {run} --out {REPAIR}/reports/{name}')
 cfg_source=read(STAGE/'A2/B1/configuration.json')
 body=f'''#!/bin/bash
set -euo pipefail
export SP_BASE_CODE={A0.parent}/model_code
export PYTHONPATH={REPAIR}/source_A0:{source}:/space/mawb/.tb_deps
{PYTHON} -m stagea_gain.repair_gpu --arm A0
export SP_BASE_CODE={STAGE}/A2/model_code
export PYTHONPATH={source}:/space/mawb/.tb_deps
{PYTHON} -m stagea_gain.repair_gpu --arm A1
{PYTHON} -m stagea_gain.repair_gpu --arm A2
'''
 worker=REPAIR/'gain_worker.sh';worker.write_text(body);subprocess.run(['bash','-n',str(worker)],check=True)
 snapshot=f"{PYTHON} {STAGE}/A2/model_code/scripts/scannet_data_snapshot.py --manifest {cfg_source['dataset_snapshot_manifest']} --sha256 {cfg_source['dataset_snapshot_sha256']} --splits val -- bash {worker}"
 script('gain_gpu','sha256sum --check SOURCE_CHECKPOINT_SHA256\n'+snapshot,gpu=True,hours=12)
 script('gain_report',f'{PYTHON} -m stagea_gain.repair_gpu --merge\nexec {PYTHON} -m stagea_gain.finalize',hours=6)
 shutil.copy2(OLDGAIN/'SOURCE_CHECKPOINT_SHA256',REPAIR/'SOURCE_CHECKPOINT_SHA256')
 tests=REPAIR/'tests';tests.mkdir()
 for name in ['test_stagea_report_repair.py','test_stagea_gain.py']:shutil.copy2(ROOT/'tests'/name,tests/name)
 # Pin critical external canonical execution files in addition to all new source files.
 external=[]
 for code in [A0.parent/'model_code',STAGE/'A2/model_code']:
  for rel in ['native_scannet/core.py','native_scannet/anchor_geometry.py','tokengs/models/qp_anchor_joint4.py','tokengs/models/qp_anchor_unposed_gt.py','tokengs/models/qp_anchor_instok_adapt.py','tokengs/rendering/sh1.py','scripts/resilient_esam_cache.py']:
   p=code/rel
   if p.exists():external.append(p)
 external += [s['config'] for s in SPECS.values()]+[s['evaluation']/'export_complete.json' for s in SPECS.values()]+[A0.parent/'siu3r_protocol/export_original.py']
 files=sorted([*source.rglob('*.py'),*(REPAIR/'source_A0').rglob('*.py'),*tests.glob('*.py'),*scripts,worker,gain/'configuration.json',REPAIR/'SOURCE_CHECKPOINT_SHA256'])
 for p in files:
  if p.suffix=='.py':ast.parse(p.read_text())
 (REPAIR/'SOURCE_SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(REPAIR))+'\n' for p in files)+''.join(sha(p)+'  '+str(p)+'\n' for p in external));subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=REPAIR,check=True,stdout=subprocess.DEVNULL)
 write(REPAIR/'PREPARED.json',dict(status='SEALED',report_bug='extract nested AP[map] before finite check/comparison',baseline_report_already_complete=read(REPAIR/'reports/baseline/COMPLETE.json')['status'],gain_runtime='fresh original A0 factory; official A1/A2 saved16 states reused; new32 per arm inferred',no_training_submitted=True,source_files=len(files),external_files=len(external)))
 print(json.dumps(read(REPAIR/'PREPARED.json')),flush=True)
if __name__=='__main__':main()
