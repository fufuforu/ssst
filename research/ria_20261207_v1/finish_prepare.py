import json,hashlib,subprocess,os,ast
from pathlib import Path
R=Path('/space/mawb/ria_20261207_retry1')
assert R.resolve()==R and str(R).startswith('/space/mawb/')
for name in ['logs','run','checkpoints','validation','runtime/tmp','runtime/cache','publication/staging']:(R/name).mkdir(parents=True,exist_ok=True)
env='''export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=ROOT/runtime/job_${SLURM_JOB_ID}/tmp
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=ROOT/runtime/job_${SLURM_JOB_ID}/cache
export TORCH_HOME=$XDG_CACHE_HOME/torch MPLCONFIGDIR=$XDG_CACHE_HOME/mpl CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton TORCH_EXTENSIONS_DIR=$XDG_CACHE_HOME/torch_extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$TORCH_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME LD_LIBRARY_PATH
sha256sum --check --quiet SOURCE_SHA256SUMS
'''.replace('ROOT',str(R))
header='''#!/bin/bash
#SBATCH --job-name=RIA_NAME
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=CPUS
#SBATCH --mem=MEM
#SBATCH --time=HOURS:00:00
#SBATCH --no-requeue
#SBATCH --output=ROOT/logs/NAME-%j.out
#SBATCH --error=ROOT/logs/NAME-%j.err
RESOURCES
set -euo pipefail
cd ROOT
'''.replace('ROOT',str(R))
dist='python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8'
stages={
 'train':dict(cpus='32',mem='240G',hours='120',resources='#SBATCH --partition=4090\n#SBATCH --nodelist=3dimage-17\n#SBATCH --gres=gpu:8',
 body=f'''{dist} gpu_gate.py
sha256sum --check --quiet SOURCE_SHA256SUMS
{dist} train_ria.py --smoke
python3 runtime.py verify_gate.py
sha256sum --check --quiet SOURCE_SHA256SUMS
{dist} train_ria.py
'''),
 'evaluate':dict(cpus='32',mem='200G',hours='120',resources='#SBATCH --partition=4090\n#SBATCH --nodelist=3dimage-17\n#SBATCH --gres=gpu:8',body=f'''{dist} evaluate_ria.py
'''),
 'summary':dict(cpus='4',mem='32G',hours='4',resources='#SBATCH --partition=4090\n#SBATCH --nodelist=3dimage-17\n#SBATCH --gres=gpu:1',body='python3 runtime.py summarize_ria.py\npython3 runtime.py stage_publication.py\n')}
for name,settings in stages.items():
    h=header.replace('NAME',name).replace('CPUS',settings['cpus']).replace('MEM',settings['mem']).replace('HOURS',settings['hours']).replace('RESOURCES',settings['resources'])
    (R/f'{name}.sbatch').write_text(h+env+settings['body'])
experiment=dict(name='RIA',date='2026-12-07',baseline_job=89557,evaluation_job=89567,variants=['B0','B0c','B1','B2','B3'],train_variants=['B0c','B1','B2','B3'],train_windows=8337,epochs=4,updates=4172,world=8,global_batch=8,seed=42,train_context=2,train_novel=2,evaluation_windows=1860,evaluation_context=2,evaluation_novel=4,only_identity_trainable=True,additional_losses=False,additional_geometry_supervision=False,formal_threshold_tuning=False,long_sequence=False,training_GPU_verified=False,root=str(R),github_repo='fufuforu/ssst',github_branch='research/ria-20261207',github_directory='research/ria_20261207_v1')
(R/'EXPERIMENT.json').write_text(json.dumps(experiment,indent=2)+'\n')
(R/'README.md').write_text('''# Reconstruction-aware Identity Association (RIA)

Independent continuation of89557/89567. Read PROTOCOL_ZH.md and REFERENCES_ZH.md.

B0 is unchanged. B0c is matched semantic-only continuation. B1 adds membership-conditioned spatial-token features; B2 adds local Child-GS correspondence and frozen OME token/group/RoPE descriptors; B3 adds geometry evidence to NEW. No additional token history is maintained. Only identity parameters train.

Training: original8337 windows,2Context+2Novel,4epochs,4172 updates,global batch8,seed42. Evaluation: original1860 windows,2Context+4Novel,Online/Final,Context/Novel/All6. Both fixed-B0-history and own-state closed-loop diagnostics are saved. Read HANDOFF_ZH.md for current job state; RUNNING does not mean GPU gate or training succeeded.

Receipts: validation/CPU_VALIDATION.json, ASSET_VALIDATION.json, DIAGNOSTIC_VALIDATION.json; GPU runtime and three-update receipts appear only when executed. Source is sealed by SOURCE_SHA256SUMS. Training restores optimizer and per-rank RNG from committed generations. All outputs remain under this experiment. Original experiments are untouched.

After completion: evaluation/run/SUMMARY.json, RESULTS_ZH.md and COMPLETE.json. Missing final outputs are pending, not a successful result. Baseline replay mismatch fails final acceptance. Original per-window traces and predictions stay on the server. GitHub stores code, protocol, validation, aggregate results and Chinese handoff, never checkpoints/data/optimizer/environment.
''')
for p in R.rglob('*.py'):
    if 'publication' not in p.parts and 'reference' not in p.parts:ast.parse(p.read_text(encoding='utf-8-sig'))
for name in stages:
    subprocess.run(['bash','-n',str(R/f'{name}.sbatch')],check=True)
files=[]
for p in R.rglob('*'):
    rel=p.relative_to(R)
    if not p.is_file() or rel.parts[0] in ['runtime','run','logs','checkpoints','publication','validation','reference']:continue
    if p.suffix in ['.py','.sbatch'] or p.name in ['DATA_PROTOCOL.json','OFFICIAL_WEIGHTS.json','EXPERIMENT.json','PROTOCOL_ZH.md','REFERENCES_ZH.md']:files.append(p)
(R/'SOURCE_SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(R))+'\n' for p in sorted(files)))
(R/'validation/CODE_VALIDATION.json').write_text(json.dumps(dict(passed=True,syntax=True,slurm_bash_syntax=True,sealed_files=len(files),source_seal_sha256=hashlib.sha256((R/'SOURCE_SHA256SUMS').read_bytes()).hexdigest()),indent=2))
print('SOURCE SEALED',len(files))
