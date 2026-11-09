#!/usr/bin/env bash
set -euo pipefail
BASE=$1
ARM=$2
STAGE=$3
while IFS= read -r name; do unset "$name"; done < <(compgen -A variable RG_)
export RG_SUPERVISED=6,12
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=/space/mawb/.cache/torch PYTHONUNBUFFERED=1
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
TRAINPY=/space/mawb/anaconda3/envs/tokengs/bin/python
SCOREPY=/space/mawb/SIU3R/.venv_gpu_v4/bin/python
cd "$BASE"
if [[ "$STAGE" == bind ]];then exec "$TRAINPY" "$BASE/bind.py";fi
if [[ "$STAGE" == smoke || "$STAGE" == shard ]]; then
    mapfile -t pins < <(/usr/bin/python3 - "$BASE/$ARM/training_configuration.json" <<'PY'
import json,sys
c=json.load(open(sys.argv[1])); print(c['dataset_snapshot_manifest']); print(c['dataset_snapshot_sha256'])
PY
)
    "$TRAINPY" "$BASE/$ARM/code/scripts/scannet_data_snapshot.py" --manifest "${pins[0]}" --sha256 "${pins[1]}" --splits val -- \
        "$TRAINPY" "$BASE/runner.py" "$ARM" "$STAGE"
    if [[ "$STAGE" == smoke ]]; then
        exec "$SCOREPY" "$BASE/runner.py" "$ARM" smoke_score
    fi
elif [[ "$STAGE" == summary ]]; then
    "$SCOREPY" "$BASE/runner.py" "$ARM" "$STAGE"
    exec "$SCOREPY" "$BASE/report.py"
else
    exec "$SCOREPY" "$BASE/runner.py" "$ARM" "$STAGE"
fi
