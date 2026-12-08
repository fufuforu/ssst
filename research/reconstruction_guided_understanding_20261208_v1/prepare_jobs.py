from pathlib import Path
import json,hashlib,ast,subprocess
R=Path('/space/mawb/reconstruction_guided_understanding_frozen89557_20261208_v1')
for name in ['results','publication','logs']:(R/name).mkdir(exist_ok=True)
header='''#!/bin/bash
#SBATCH --job-name=UGO_frozen500
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=3090,4090
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=120:00:00
#SBATCH --nice=10000
#SBATCH --no-requeue
#SBATCH --output=ROOT/logs/pipeline-%j.out
#SBATCH --error=ROOT/logs/pipeline-%j.err
set -euo pipefail
cd ROOT
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME=ROOT/runtime/cache/torch
export TMPDIR=ROOT/runtime/job_${SLURM_JOB_ID}/tmp
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=ROOT/runtime/job_${SLURM_JOB_ID}/cache
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton TORCH_EXTENSIONS_DIR=$XDG_CACHE_HOME/torch_extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME LD_LIBRARY_PATH
sha256sum --check --quiet SOURCE_SHA256SUMS
'''.replace('ROOT',str(R))
dist='python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8'
body=f'''{dist} gpu_gate.py
for variant in U1 U2 U3; do
  sha256sum --check --quiet SOURCE_SHA256SUMS
  {dist} train.py "$variant" --smoke
done
python3 runtime.py verify_gate.py
for variant in U0 U1 U2 U3; do
  sha256sum --check --quiet SOURCE_SHA256SUMS
  if [ "$variant" != U0 ]; then {dist} train.py "$variant"; fi
  sha256sum --check --quiet SOURCE_SHA256SUMS
  {dist} evaluate.py "$variant"
done
python3 runtime.py summarize.py
python3 runtime.py publish_snapshot.py
'''
(R/'pipeline.sbatch').write_text(header+body);subprocess.run(['bash','-n',str(R/'pipeline.sbatch')],check=True)
data=dict(name='Reconstruction-guided Object Understanding',variants=['U0','U1','U2','U3'],base=89557,identity='RIA_B0c_frozen',train_windows=8337,context=2,novel=2,epochs=None,updates=500,world=8,seed=42,eval_windows=1860,eval_context=2,eval_novel=4,original_trainable=[],other_original_parameters_frozen=True,all_original_parameters_frozen=True,U0_updates=0,short_budget=True,only_trainable_prefix='objects.history_guidance.',oracle=False,retokenization=False,partition='3090,4090',GPU=8,nice=10000,resource_reason='User explicitly expanded to3090/4090 in addition toA6000; single job/single node8GPU; reduced priority; allU groups in one allocation for common hardware; Retokenization job unchanged',GPU_verified=False,root=str(R),github_branch='research/reconstruction-guided-understanding-20261208',github_directory='research/reconstruction_guided_understanding_20261208_v1')
(R/'EXPERIMENT.json').write_text(json.dumps(data,indent=2))
refs={str(p.relative_to(R/'reference')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'reference').rglob('*') if p.is_file() and p.suffix!='.pt' and p.name!='LITERATURE_SHA256.json'}
(R/'reference/LITERATURE_SHA256.json').write_text(json.dumps(refs,indent=2))
files=[]
for p in R.rglob('*'):
    if not p.is_file() or p.relative_to(R).parts[0] in ['reference','runtime','run','results','logs','validation','publication','cleanup']:continue
    if p.name in ['HANDOFF_ZH.md','README.md']:continue
    if p.suffix in ['.py','.sbatch','.md'] or p.name in ['DATA_PROTOCOL.json','OFFICIAL_WEIGHTS.json','LOCAL_PERCEPTUAL_WEIGHTS.json','EXPERIMENT.json']:files.append(p)
for p in files:
    if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8-sig'))
(R/'SOURCE_SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(R))+'\n' for p in sorted(files)))
(R/'validation/CODE_VALIDATION.json').write_text(json.dumps(dict(passed=True,python_syntax=True,bash_syntax=True,sealed_files=len(files),source_seal_sha256=hashlib.sha256((R/'SOURCE_SHA256SUMS').read_bytes()).hexdigest()),indent=2))
print('SEALED',len(files))
