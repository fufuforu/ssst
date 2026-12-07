#!/bin/bash
#SBATCH --job-name=OMEV1_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4090:8
#SBATCH --partition=4090
#SBATCH --nodelist=3dimage-17
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/ome_v1_residual_admission_20261207_split_v2/logs/short-%j.out
#SBATCH --error=/space/mawb/ome_v1_residual_admission_20261207_split_v2/logs/short-%j.err
set -euo pipefail
cd /space/mawb/ome_v1_residual_admission_20261207_split_v2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=$PWD/runtime/job_${SLURM_JOB_ID}/tmp TMP=$PWD/runtime/job_${SLURM_JOB_ID}/tmp TEMP=$PWD/runtime/job_${SLURM_JOB_ID}/tmp
export XDG_CACHE_HOME=$PWD/runtime/job_${SLURM_JOB_ID}/cache
export TORCH_HOME=$XDG_CACHE_HOME/torch MPLCONFIGDIR=$XDG_CACHE_HOME/mpl
export CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton TORCH_EXTENSIONS_DIR=$XDG_CACHE_HOME/torch_extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME LD_LIBRARY_PATH
sha256sum --check --quiet SOURCE_SHA256SUMS
/usr/bin/python3 validate_seal.py --suite short
/usr/bin/python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 experiment.py --stage gate --suite short
/usr/bin/python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 experiment.py --stage experiment --suite short
