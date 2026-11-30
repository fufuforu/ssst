#!/bin/bash
#SBATCH --job-name=StreamID_A2_scale_fix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --partition=3090
#SBATCH --nodelist=3dimage-12
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=120:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_scale_v3/logs/train-%j.out
#SBATCH --error=/space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_scale_v3/logs/train-%j.err
set -euo pipefail
cd /space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_scale_v3/source
export PYTHONPATH=/space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_scale_v3/source:/space/mawb/.tb_deps
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=/space/mawb/.cache/torch
export TMPDIR=/space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_scale_v3/runtime/job_${SLURM_JOB_ID}/tmp
export TMP=$TMPDIR TEMP=$TMPDIR
export XDG_CACHE_HOME=/space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_scale_v3/runtime/job_${SLURM_JOB_ID}/cache
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl
export CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME LD_LIBRARY_PATH
sha256sum --check /space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_scale_v3/SOURCE_SHA256SUMS
exec /usr/bin/python3 /space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_scale_v3/node_runtime.py --root /space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_scale_v3 -- -m torch.distributed.run --standalone --nproc_per_node=8 -m streamid.formal_train --experiment-root /space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_scale_v3 --output-dir /space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_scale_v3/run
