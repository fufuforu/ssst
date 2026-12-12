#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=4090
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/persistent_object_joint_1epoch_20261212_v1_retry1/logs/%x-%j.out
#SBATCH --error=/space/mawb/persistent_object_joint_1epoch_20261212_v1_retry1/logs/%x-%j.err
#SBATCH --time=24:00:00
set -euo pipefail
ROOT=/space/mawb/persistent_object_joint_1epoch_20261212_v1_retry1
cd "$ROOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME LD_LIBRARY_PATH
JOB="$ROOT/runtime/job_${SLURM_JOB_ID}"
mkdir -p "$JOB/tmp" "$JOB/cache"
export TMPDIR="$JOB/tmp" TMP="$JOB/tmp" TEMP="$JOB/tmp" XDG_CACHE_HOME="$JOB/cache"
export TORCH_HOME="$ROOT/runtime/cache/torch" MPLCONFIGDIR="$JOB/cache/mpl"
export CUDA_CACHE_PATH="$JOB/cache/cuda" TRITON_CACHE_DIR="$JOB/cache/triton" TORCH_EXTENSIONS_DIR="$JOB/cache/torch_extensions"
python3 "$ROOT/verify_snapshot.py"
ARM=${1:?Provide A/B/C}
RESUME=()
if [ -f "$ROOT/runs/$ARM/CHECKPOINT.json" ]; then RESUME=(--resume); fi
python3 "$ROOT/runtime.py" -- -m torch.distributed.run --standalone --nproc_per_node=8 "$ROOT/train_joint.py" --arm "$ARM" --phase train "${RESUME[@]}"
