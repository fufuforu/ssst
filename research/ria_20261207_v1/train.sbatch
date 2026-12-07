#!/bin/bash
#SBATCH --job-name=RIA_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=120:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/ria_20261207_retry1/logs/train-%j.out
#SBATCH --error=/space/mawb/ria_20261207_retry1/logs/train-%j.err
#SBATCH --partition=4090
#SBATCH --nodelist=3dimage-17
#SBATCH --gres=gpu:8
set -euo pipefail
cd /space/mawb/ria_20261207_retry1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/space/mawb/ria_20261207_retry1/runtime/job_${SLURM_JOB_ID}/tmp
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=/space/mawb/ria_20261207_retry1/runtime/job_${SLURM_JOB_ID}/cache
export TORCH_HOME=$XDG_CACHE_HOME/torch MPLCONFIGDIR=$XDG_CACHE_HOME/mpl CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton TORCH_EXTENSIONS_DIR=$XDG_CACHE_HOME/torch_extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$TORCH_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME LD_LIBRARY_PATH
sha256sum --check --quiet SOURCE_SHA256SUMS
python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 gpu_gate.py
sha256sum --check --quiet SOURCE_SHA256SUMS
python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 train_ria.py --smoke
python3 runtime.py verify_gate.py
sha256sum --check --quiet SOURCE_SHA256SUMS
python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 train_ria.py
