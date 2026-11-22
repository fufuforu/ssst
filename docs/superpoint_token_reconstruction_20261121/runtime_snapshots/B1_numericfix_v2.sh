#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCH_HOME=/space/mawb/.cache/torch
export SP_BASE_CODE=/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/model_code
export PYTHONPATH=/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2/source:/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/source:/space/mawb/.tb_deps
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export RG_SUPERVISED=6,12
export TMPDIR=/tmp/mawb_sprecon_${SLURM_JOB_ID}
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
unset SSST_RUNTIME_CONFIG SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
cd /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2/source
cd /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2
sha256sum --check SOURCE_SHA256SUMS
trap 'rc=$?; /space/mawb/anaconda3/envs/tokengs/bin/python -m sprecon.failure /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2 "$rc"' ERR
/space/mawb/anaconda3/envs/tokengs/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2 --smoke
/space/mawb/anaconda3/envs/tokengs/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2
/space/mawb/anaconda3/envs/tokengs/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.evaluate --run /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/numericfix_comparison_v2 --arm B1
