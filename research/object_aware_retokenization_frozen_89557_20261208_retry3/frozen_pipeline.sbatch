#!/bin/bash
#SBATCH --job-name=Frozen89557_Retoken
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --partition=3090,4090
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=120:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/object_aware_retokenization_frozen_89557_20261208_retry3/logs/pipeline-%j.out
#SBATCH --error=/space/mawb/object_aware_retokenization_frozen_89557_20261208_retry3/logs/pipeline-%j.err
set -euo pipefail
cd /space/mawb/object_aware_retokenization_frozen_89557_20261208_retry3
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR=$PWD/runtime/job_${SLURM_JOB_ID}/tmp TMP=$PWD/runtime/job_${SLURM_JOB_ID}/tmp TEMP=$PWD/runtime/job_${SLURM_JOB_ID}/tmp
export XDG_CACHE_HOME=$PWD/runtime/job_${SLURM_JOB_ID}/cache TORCH_HOME=$PWD/runtime/cache/torch
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton TORCH_EXTENSIONS_DIR=$XDG_CACHE_HOME/torch_extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME LD_LIBRARY_PATH
sha256sum --check --quiet SOURCE_SHA256SUMS
python3 validate_assets.py
METRIC_TEST_BACKEND=nccl python3 runtime.py validate_metric_sync.py
python3 runtime.py validate_renderer_gpu.py
python3 runtime.py validate_deterministic_support.py cuda
python3 runtime.py validate_frozen.py cuda
python3 runtime.py validate_retoken_amp.py cuda
python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 verify_frozen_controls.py
for arm in R2 R3; do
  python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 train_frozen.py --arm "$arm" --stage gate
done
for arm in R0 R1; do
  python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 eval_retoken.py --arm "$arm"
done
for arm in R2 R3; do
  sha256sum --check --quiet SOURCE_SHA256SUMS
  python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 train_frozen.py --arm "$arm" --stage train
  python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 eval_retoken.py --arm "$arm"
done
python3 runtime.py summarize_frozen.py
python3 publish.py --results
