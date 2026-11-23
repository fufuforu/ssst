#!/bin/bash
#SBATCH --job-name=StageA2_structure_controls
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --partition=3090,4090,a6000
#SBATCH --gres=gpu:1
#SBATCH --exclude=3dimage-12,3dimage-13
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a2_structural_20261123_v1/controls_v1/logs/%j.out
#SBATCH --error=/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a2_structural_20261123_v1/controls_v1/logs/%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCH_HOME=/space/mawb/.cache/torch
export SP_BASE_CODE=/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/local_counterfactual_v3_stable_alpha/model_code
export PYTHONPATH=/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a2_structural_20261123_v1/controls_v1/source:/space/mawb/.tb_deps
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export RG_SUPERVISED=6,12
export TMPDIR=/tmp/mawb_stageA2_${SLURM_JOB_ID}
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
unset SSST_RUNTIME_CONFIG SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
cd /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a2_structural_20261123_v1/controls_v1
sha256sum --check SOURCE_SHA256SUMS
sha256sum --check CHECKPOINT_SHA256
(cd /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/local_counterfactual_v3_stable_alpha && sha256sum --check SOURCE_SHA256SUMS)
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv > GPU_ALLOCATION.csv
/space/mawb/anaconda3/envs/tokengs/bin/python /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/local_counterfactual_v3_stable_alpha/model_code/scripts/scannet_data_snapshot.py --manifest /space/blocks/mawb_qpanchor1_verified_data_20261028_v1/manifest.json --sha256 012e2846cec7d440bbad291ad5d0a4049306598b140d0a2d711eb8665c1e37f2 --splits val -- /space/mawb/anaconda3/envs/tokengs/bin/python -m stagea2.run_controls --run /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a2_structural_20261123_v1/controls_v1
