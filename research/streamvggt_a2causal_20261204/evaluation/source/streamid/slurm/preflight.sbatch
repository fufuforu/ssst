#!/bin/bash
#SBATCH --job-name=StreamID_v1_check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --partition=a6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/streamvggt_motip_v1_20261129/validation_v1/logs/preflight-%j.out
#SBATCH --error=/space/mawb/streamvggt_motip_v1_20261129/validation_v1/logs/preflight-%j.err
set -euo pipefail
EXPERIMENT_ROOT=/space/mawb/streamvggt_motip_v1_20261129
RUNTIME_ENV=/space/mawb/object_guided_streaming_b2_20261126/shared_environment
cd "$EXPERIMENT_ROOT/validation_v1/source"
export PYTHONPATH="$EXPERIMENT_ROOT/validation_v1/source:/space/mawb/.tb_deps"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PATH="$RUNTIME_ENV/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$RUNTIME_ENV/lib"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=/space/mawb/.cache/torch
export TMPDIR="$EXPERIMENT_ROOT/validation_v1/runtime/job_${SLURM_JOB_ID}/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$EXPERIMENT_ROOT/validation_v1/runtime/job_${SLURM_JOB_ID}/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
sha256sum --check "$EXPERIMENT_ROOT/validation_v1/SOURCE_SHA256SUMS"
exec "$RUNTIME_ENV/bin/python" -m streamid.gpu_preflight --root "$EXPERIMENT_ROOT" --run "$EXPERIMENT_ROOT/validation_v1/run" --overfit-steps 256 --scenes 2
