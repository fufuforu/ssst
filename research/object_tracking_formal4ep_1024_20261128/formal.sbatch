#!/bin/bash
#SBATCH --job-name=ObjTrackV2KnownK_formal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --partition=3090,4090
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=168:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/object_tracking_formal4ep_1024_20261128/logs/formal-%j.out
#SBATCH --error=/space/mawb/object_tracking_formal4ep_1024_20261128/logs/formal-%j.err
set -euo pipefail
cd /space/mawb/object_tracking_formal4ep_1024_20261128
export PYTHONPATH=/space/mawb/object_tracking_formal4ep_1024_20261128:/space/mawb/.tb_deps
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PATH=/space/mawb/object_guided_streaming_b2_20261126/shared_environment/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/space/mawb/object_guided_streaming_b2_20261126/shared_environment/lib
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export TMPDIR=/space/mawb/object_tracking_formal4ep_1024_20261128/runtime/job_${SLURM_JOB_ID}/tmp
export TMP=$TMPDIR TEMP=$TMPDIR
export XDG_CACHE_HOME=/space/mawb/object_tracking_formal4ep_1024_20261128/runtime/job_${SLURM_JOB_ID}/cache
export TORCH_HOME=/space/mawb/.cache/torch
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl
export CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT SSST_RUNTIME_CONFIG SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA
sha256sum --check SOURCE_SHA256SUMS
exec /usr/bin/env -u LD_LIBRARY_PATH -u PYTHONHOME /usr/bin/python3 /space/mawb/object_tracking_formal4ep_1024_20261128/node_runtime.py --root /space/mawb/object_tracking_formal4ep_1024_20261128 -- -m torch.distributed.run --standalone --nproc_per_node=8 -m b2.train --manifest /space/mawb/object_tracking_formal4ep_1024_20261128/sequence_manifest.json --cache /space/mawb/object_tracking_formal4ep_1024_20261128/data_cache --config /space/mawb/object_tracking_formal4ep_1024_20261128/config.json --output /space/mawb/object_tracking_formal4ep_1024_20261128/formal --tensorboard /space/mawb/object_tracking_formal4ep_1024_20261128/tensorboard/formal --require-preflight /space/mawb/object_tracking_formal4ep_1024_20261128/preflight/COMPLETE.json --require-short /space/mawb/object_tracking_formal4ep_1024_20261128/short_training/COMPLETE.json --skip-short-quality-gate --final-checkpoint-only --final-validation-only
