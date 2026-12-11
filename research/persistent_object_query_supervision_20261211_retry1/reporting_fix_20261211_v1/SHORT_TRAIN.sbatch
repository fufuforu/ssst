#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=3090,4090,a6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/persistent_object_query_supervision_20261211_retry1/logs/short-%x-%j.out
#SBATCH --error=/space/mawb/persistent_object_query_supervision_20261211_retry1/logs/short-%x-%j.err
set -euo pipefail
ROOT=/space/mawb/persistent_object_query_supervision_20261211_retry1
cd "$ROOT"
STAGE=${1:?Provide baseline or P1a/P1b/P2a/P2b}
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
python3 "$ROOT/runtime.py" -- "$ROOT/reporting_fix_20261211_v1/run_stage.py" --stage "$STAGE"
