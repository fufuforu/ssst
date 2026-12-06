#!/bin/bash
#SBATCH --job-name=A2PredCam_v3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --partition=4090
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=120:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/logs/A2PredCam_v3-%j.out
#SBATCH --error=/space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/logs/A2PredCam_v3-%j.err
set -euo pipefail
cd /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME=/space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/runtime/cache/torch
export TMPDIR=/space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/runtime/job_${SLURM_JOB_ID}/tmp
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=/space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/runtime/job_${SLURM_JOB_ID}/cache
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton TORCH_EXTENSIONS_DIR=$XDG_CACHE_HOME/torch_extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME LD_LIBRARY_PATH
/usr/bin/python3 /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/verify_local_assets.py
sha256sum --check --quiet /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/SOURCE_SHA256SUMS
sha256sum --check --quiet /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_siu3r1860_20261206_v3/SOURCE_SHA256SUMS
/usr/bin/python3 /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 -m streamid.train_distilled --root /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3 --run-name preflight_retry1 --smoke

sha256sum --check --quiet /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/SOURCE_SHA256SUMS
sha256sum --check --quiet /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_siu3r1860_20261206_v3/SOURCE_SHA256SUMS
/usr/bin/python3 /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/runtime.py /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/verify_preflight.py --gate preflight_retry1
exec /usr/bin/python3 /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8 -m streamid.train_distilled --root /space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3 --run-name run --gate preflight_retry1
