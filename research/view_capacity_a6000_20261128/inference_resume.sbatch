#!/bin/bash
#SBATCH --job-name=TokenScene_view_capacity
#SBATCH --partition=a6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=48:00:00
#SBATCH --output=/space/mawb/view_capacity_a6000_20261128/logs/inference-resume-%j.out
#SBATCH --error=/space/mawb/view_capacity_a6000_20261128/logs/inference-resume-%j.err
set -euo pipefail
cd /space/mawb/view_capacity_a6000_20261128
export PYTHONPATH=/space/mawb/view_capacity_a6000_20261128:/space/mawb/.tb_deps
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export TORCH_HOME=/space/mawb/.cache/torch
export TMPDIR=/space/mawb/view_capacity_a6000_20261128/runtime/job_${SLURM_JOB_ID}/tmp
export XDG_CACHE_HOME=/space/mawb/view_capacity_a6000_20261128/runtime/job_${SLURM_JOB_ID}/cache
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl
export CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
sha256sum --check SOURCE_SHA256SUMS
exec /usr/bin/env -u PYTHONHOME -u LD_LIBRARY_PATH /usr/bin/python3 /space/mawb/view_capacity_a6000_20261128/node_runtime.py --root /space/mawb/view_capacity_a6000_20261128 -- /space/mawb/view_capacity_a6000_20261128/capacity.py --root /space/mawb/view_capacity_a6000_20261128 --infer-only
