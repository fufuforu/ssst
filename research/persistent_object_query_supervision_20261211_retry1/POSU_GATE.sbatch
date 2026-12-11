#!/bin/bash
#SBATCH --job-name=POQr1_gate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=3090,4090,a6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/persistent_object_query_supervision_20261211_retry1/logs/gate-%j.out
#SBATCH --error=/space/mawb/persistent_object_query_supervision_20261211_retry1/logs/gate-%j.err
set -euo pipefail
ROOT=/space/mawb/persistent_object_query_supervision_20261211_retry1
cd "$ROOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME LD_LIBRARY_PATH
JOB="$ROOT/runtime/job_${SLURM_JOB_ID}"
mkdir -p "$JOB/tmp" "$JOB/cache" "$JOB/logs"
export TMPDIR="$JOB/tmp" TMP="$JOB/tmp" TEMP="$JOB/tmp" XDG_CACHE_HOME="$JOB/cache"
export TORCH_HOME="$ROOT/runtime/cache/torch" MPLCONFIGDIR="$JOB/cache/mpl"
export CUDA_CACHE_PATH="$JOB/cache/cuda" TRITON_CACHE_DIR="$JOB/cache/triton" TORCH_EXTENSIONS_DIR="$JOB/cache/torch_extensions"
# Snapshot hashes were sealed before submission. Never execute changed source.
python3 verify_snapshot.py
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$JOB/logs/GPU.csv"
set +e
for variant in P1a P1b P2a P2b; do
 python3 "$ROOT/runtime.py" -- "$ROOT/persistent_gpu_gate.py" --branch "$ROOT" --variant "$variant" > "$JOB/logs/$variant.log" 2>&1
 echo "$variant $?" >> "$JOB/exit_codes.txt"
done
set -e
python3 - "$ROOT" "$JOB" <<'PY'
import json,os,sys
from pathlib import Path
root,job=map(Path,sys.argv[1:]);codes={v:int(c) for v,c in (line.split() for line in (job/'exit_codes.txt').read_text().splitlines())}
status='COMPLETED' if all(c==0 for c in codes.values()) else 'FAILED'
receipt=dict(status=status,job_id=os.environ['SLURM_JOB_ID'],node=os.uname().nodename,variants=codes,GPU=(job/'logs/GPU.csv').read_text())
(root/'gates/GATE_JOB_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
if status!='COMPLETED':raise SystemExit(1)
PY
