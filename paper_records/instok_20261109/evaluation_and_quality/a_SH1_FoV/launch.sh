#!/usr/bin/env bash
set -euo pipefail
RUN_ROOT=$1
STAGE=$2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME=/space/mawb/.cache/torch
unset SSST_RUNTIME_CONFIG SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA SSST_RUNTIME_CANONICAL_SAM_MANIFEST
cd "$RUN_ROOT"
case "$STAGE" in
smoke_generate|generate)
    export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
    exec /space/mawb/anaconda3/envs/tokengs/bin/python -u "$RUN_ROOT/code/scripts/scannet_data_snapshot.py" --manifest /space/blocks/mawb_qpanchor1_verified_data_20261028_v1/manifest.json --sha256 012e2846cec7d440bbad291ad5d0a4049306598b140d0a2d711eb8665c1e37f2 --splits val -- /space/mawb/anaconda3/envs/tokengs/bin/python -u "$RUN_ROOT/generate.py" "$STAGE"
    ;;
smoke_render|render)
    exec /space/mawb/SIU3R/.venv_gpu_v4/bin/python -u "$RUN_ROOT/render.py" "$STAGE"
    ;;
*) exec /space/mawb/SIU3R/.venv_gpu_v4/bin/python -u "$RUN_ROOT/pipeline.py" "$STAGE" ;;
esac
