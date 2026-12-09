#!/bin/bash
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
#SBATCH --output=/space/mawb/reconstruction_guided_understanding_frozen89557_20261208_v1/logs/pipeline-%j.out
#SBATCH --error=/space/mawb/reconstruction_guided_understanding_frozen89557_20261208_v1/logs/pipeline-%j.err
set -euo pipefail
cd /space/mawb/reconstruction_guided_understanding_frozen89557_20261208_v1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME=/space/mawb/reconstruction_guided_understanding_frozen89557_20261208_v1/runtime/cache/torch
export TMPDIR=/space/mawb/reconstruction_guided_understanding_frozen89557_20261208_v1/runtime/job_${SLURM_JOB_ID}/tmp
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=/space/mawb/reconstruction_guided_understanding_frozen89557_20261208_v1/runtime/job_${SLURM_JOB_ID}/cache
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton TORCH_EXTENSIONS_DIR=$XDG_CACHE_HOME/torch_extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME LD_LIBRARY_PATH
sha256sum --check --quiet SOURCE_SHA256SUMS
python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 gpu_gate.py
for variant in U1 U2 U3; do
  sha256sum --check --quiet SOURCE_SHA256SUMS
  python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 train.py "$variant" --smoke
done
python3 runtime.py verify_gate.py
for variant in U0 U1 U2 U3; do
  sha256sum --check --quiet SOURCE_SHA256SUMS
  if [ "$variant" != U0 ]; then python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 train.py "$variant"; fi
  sha256sum --check --quiet SOURCE_SHA256SUMS
  python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 evaluate.py "$variant"
done
python3 runtime.py summarize.py
python3 runtime.py publish_snapshot.py
