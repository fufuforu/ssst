#!/bin/bash
set -euo pipefail
cd "${SSST_LOCAL_CODE:?}"
base="$1";arm="$2";mode="$3";run="$base/$arm"
while IFS= read -r name;do unset "$name";done < <(compgen -A variable RG_)
export RG_SUPERVISED=6,12
PY=/space/mawb/anaconda3/envs/tokengs/bin/python
[[ "$(git rev-parse HEAD)" == "$SSST_RUNTIME_CODE_SHA" ]]
git diff --quiet HEAD -- scripts tokengs native_scannet third_party/native_querysplat
/usr/bin/python3 -c 'import json,sys,os;json.dump(dict(stage=sys.argv[2],node=os.uname().nodename),open(sys.argv[1],"x"))' "$run/STARTED_${mode}_${SLURM_JOB_ID}.json" "$mode"
trap 'rc=$?; /usr/bin/python3 -c '\''import json,sys;json.dump(dict(status="FAILED",stage=sys.argv[2],exit_code=int(sys.argv[3])),open(sys.argv[1],"w"))'\'' "$run/JOB_FAILED_${mode}.json" "$mode" "$rc"' ERR
if [[ "$mode" != smoke && "$mode" != train ]];then exit 2;fi
mapfile -t pins < <(/usr/bin/python3 -c 'import json,sys;c=json.load(open(sys.argv[1]));print(c["dataset_snapshot_manifest"]);print(c["dataset_snapshot_sha256"])' "$SSST_RUNTIME_CONFIG")
command=("$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 -- scripts/train_instok_Dfresh_continue.py --run-root "$run")
if [[ "$mode" == smoke ]];then command+=(--smoke);fi
"$PY" scripts/scannet_data_snapshot.py --manifest "${pins[0]}" --sha256 "${pins[1]}" --splits train -- "${command[@]}"
