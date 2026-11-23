#!/bin/bash
#SBATCH --job-name=SP_B3_fixv2_export
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:4
#SBATCH --partition=3090,4090,a6000
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/ssst_vggt_overfit_diagnostics_v1/docs/superpoint_surface_components_20261122/LOGS/export-fixv2-%j.out
#SBATCH --error=/space/mawb/ssst_vggt_overfit_diagnostics_v1/docs/superpoint_surface_components_20261122/LOGS/export-fixv2-%j.err
#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCH_HOME=/space/mawb/.cache/torch
export SP_BASE_CODE=/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/model_code
export PYTHONPATH=/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_surface_components_20261122_v2/source:/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/source:/space/mawb/.tb_deps
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export RG_SUPERVISED=6,12
export TMPDIR=/tmp/mawb_sprecon_${SLURM_JOB_ID}
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
unset SSST_RUNTIME_CONFIG SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
cd /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_surface_components_20261122_v2/source
cd /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_surface_components_20261122_v2
sha256sum --check SOURCE_SHA256SUMS
exec /space/mawb/anaconda3/envs/tokengs/bin/python /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/model_code/scripts/scannet_data_snapshot.py --manifest /space/blocks/mawb_qpanchor1_verified_data_20261028_v1/manifest.json --sha256 012e2846cec7d440bbad291ad5d0a4049306598b140d0a2d711eb8665c1e37f2 --splits val -- /space/mawb/anaconda3/envs/tokengs/bin/python /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_surface_components_20261122_v2/siu3r_protocol/siu3r_protocol.py --run /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_surface_components_20261122_v2 --stage export --arm B3 --source /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_surface_components_20261122_v2/siu3r_protocol
