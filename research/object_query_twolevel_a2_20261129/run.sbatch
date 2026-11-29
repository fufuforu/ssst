#!/bin/bash
#SBATCH --job-name=A2_B2_JointPreflight
#SBATCH --partition=3090,4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/object_query_twolevel_a2_joint_retry2_20261129/logs/screen-%j.out
#SBATCH --error=/space/mawb/object_query_twolevel_a2_joint_retry2_20261129/logs/screen-%j.err
set -euo pipefail
cd /space/mawb/object_query_twolevel_a2_joint_retry2_20261129
export PYTHONPATH=/space/mawb/object_query_twolevel_a2_joint_retry2_20261129:/space/mawb/object_query_twolevel_a2_joint_retry2_20261129/variants/b2:/space/mawb/.tb_deps
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export TORCH_HOME=/space/mawb/.cache/torch
export TMPDIR=/space/mawb/object_query_twolevel_a2_joint_retry2_20261129/runtime/job_${SLURM_JOB_ID}/tmp
export TMP=$TMPDIR TEMP=$TMPDIR
export XDG_CACHE_HOME=/space/mawb/object_query_twolevel_a2_joint_retry2_20261129/runtime/job_${SLURM_JOB_ID}/cache
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl
export CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME
sha256sum --check SOURCE_SHA256SUMS
exec /usr/bin/env -u LD_LIBRARY_PATH -u PYTHONHOME /usr/bin/python3 node_runtime.py --root /space/mawb/object_query_twolevel_a2_joint_retry2_20261129 -- -m torch.distributed.run --standalone --nproc_per_node=8 -m screen.joint
