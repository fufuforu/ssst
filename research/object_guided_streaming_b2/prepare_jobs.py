# SPDX-License-Identifier: Apache-2.0
"""Prepare scripts only; formal submission is gated by completed GPU receipts."""
import hashlib,json,subprocess
from pathlib import Path
from b2.config import Config

root=Path(__file__).resolve().parent
c=Config()
if not (root/'config.json').exists():(root/'config.json').write_text(json.dumps(c.to_dict(),indent=2)+'\n')
c=Config(**json.loads((root/'config.json').read_text()))
runtime=Path('/space/mawb/tokenscene3d_streaming_a2_parityfix_20261125/runtime/job_87715/environment')
python=runtime/'bin/python'
(root/'logs').mkdir(exist_ok=True)
base=f'''set -euo pipefail
cd {root}
export PYTHONPATH={root}:/space/mawb/.tb_deps
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PATH={runtime}/bin:/usr/bin:/bin
export LD_LIBRARY_PATH={runtime}/lib
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export TMPDIR={root}/runtime/job_${{SLURM_JOB_ID}}/tmp
export TMP=$TMPDIR TEMP=$TMPDIR
export XDG_CACHE_HOME={root}/runtime/job_${{SLURM_JOB_ID}}/cache
export TORCH_HOME=/space/mawb/.cache/torch
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl
export CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT SSST_RUNTIME_CONFIG SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA
sha256sum --check SOURCE_SHA256SUMS
'''
train=f'{python} -m torch.distributed.run --standalone --nproc_per_node=4 -m b2.train --manifest {root}/sequence_manifest.json --cache {root}/data_cache --config {root}/config.json'
train=train.replace(str(root/'data_cache'),'/space/mawb/streaming_tokenscene3d_v1_all_admission_20261125/data_cache')
commands=dict(preflight=(1,f'{python} -m b2.preflight --root {root}'),
              worst_case=(1,f'{python} -m b2.preflight --root {root} --worst-case'),
              short=(4,train+f' --output {root}/short --short-steps 128 --tensorboard {root}/tensorboard/short'),
              formal=(4,train+f' --output {root}/formal --tensorboard {root}/tensorboard/formal --require-preflight {root}/preflight/COMPLETE.json --require-short {root}/short/COMPLETE.json'))
for name,(cards,command) in commands.items():
    body=f'''#!/bin/bash
#SBATCH --job-name=B2_{name}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:{cards}
#SBATCH --partition=a6000
#SBATCH --cpus-per-task={16 if cards==4 else 8}
#SBATCH --mem={200 if cards==4 else 96}G
#SBATCH --time={120 if name=='formal' else 24}:00:00
#SBATCH --no-requeue
#SBATCH --output={root}/logs/{name}-%j.out
#SBATCH --error={root}/logs/{name}-%j.err
'''+base+'exec '+command+'\n'
    (root/f'{name}.sbatch').write_text(body)
    subprocess.run(['bash','-n',str(root/f'{name}.sbatch')],check=True)
pins=[*root.glob('b2/*.py'),*root.glob('streaming_v1/*.py'),*root.glob('tests/*.py'),*root.glob('*.sbatch'),root/'config.json',root/'sequence_manifest.json']
(root/'SOURCE_SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(root))+'\n' for p in sorted(pins)))
(root/'PREPARED.json').write_text(json.dumps(dict(status='SCRIPTS_PREPARED_ONLY',formal_submitted=False,
      candidate_tokens=4096,children=16,max_scene_tokens=None,full_BPTT=True,
      resource_plan='A6000 48GiB; actual full-width GPU memory unverified; no reduction of core settings'),indent=2)+'\n')
