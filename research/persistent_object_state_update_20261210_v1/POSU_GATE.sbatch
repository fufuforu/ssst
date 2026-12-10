#!/bin/bash
#SBATCH --job-name=POSU_gate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=3090,4090,a6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/persistent_object_state_update_20261210_v1/logs/gate-%j.out
#SBATCH --error=/space/mawb/persistent_object_state_update_20261210_v1/logs/gate-%j.err
set -euo pipefail
ROOT=/space/mawb/persistent_object_state_update_20261210_v1
cd "$ROOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME LD_LIBRARY_PATH
JOB="$ROOT/runtime/job_${SLURM_JOB_ID}"
mkdir -p "$JOB/tmp" "$JOB/cache" "$JOB/logs" "$ROOT/logs" "$ROOT/gates"
export TMPDIR="$JOB/tmp" TMP="$JOB/tmp" TEMP="$JOB/tmp"
export XDG_CACHE_HOME="$JOB/cache" TORCH_HOME="$ROOT/runtime/cache/torch"
export MPLCONFIGDIR="$JOB/cache/mpl" CUDA_CACHE_PATH="$JOB/cache/cuda"
export TRITON_CACHE_DIR="$JOB/cache/triton" TORCH_EXTENSIONS_DIR="$JOB/cache/torch_extensions"
set +e
python3 persistent_gpu_gate.py --branch "$ROOT" --variant P1 >"$JOB/logs/P1.log" 2>&1; P1=$?
python3 persistent_gpu_gate.py --branch "$ROOT" --variant P2 >"$JOB/logs/P2.log" 2>&1; P2=$?
python3 persistent_gpu_gate.py --branch "$ROOT" --variant P3 >"$JOB/logs/P3.log" 2>&1; P3=$?
set -e
python3 - "$ROOT" "$JOB" "$P1" "$P2" "$P3" <<'PY'
import json,sys
from pathlib import Path
root,job=Path(sys.argv[1]),Path(sys.argv[2])
codes=sys.argv[3:]
receipt={"status":"COMPLETED" if codes==["0","0","0"] else "FAILED",
         "job_id":job.name.split("job_",1)[-1],"node":"any-available-gpu","gpu":"1xGPU",
         "variants":{"P1":int(sys.argv[3]),"P2":int(sys.argv[4]),"P3":int(sys.argv[5])},
         "logs":{v:str(job/"logs"/(v+".log")) for v in ("P1","P2","P3")}}
tmp=root/"gates/POSU_GATE_RECEIPT.tmp";tmp.write_text(json.dumps(receipt,indent=2)+"\n");tmp.replace(root/"gates/POSU_GATE_RECEIPT.json")
if receipt["status"]!="COMPLETED":raise SystemExit(1)
PY
