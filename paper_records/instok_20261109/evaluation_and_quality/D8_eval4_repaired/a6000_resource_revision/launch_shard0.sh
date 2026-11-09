#!/usr/bin/env bash
set -euo pipefail
BASE=$1
/usr/bin/python3 - "$BASE" <<'PYCODE'
from pathlib import Path
import json,shutil,datetime
import sys
b=Path(sys.argv[1]);cfg=json.loads((b/'fresh4/EVAL_CONFIG.json').read_text());root=Path(cfg['artifact_root']);backup=root/'retired_80721_0';backup.mkdir(exist_ok=False)
p=root/'shard_00'
if p.exists():shutil.move(str(p),str(backup/'shard_00'))
p=b/'fresh4/SHARD_00_COMPLETE.json'
if p.exists():shutil.move(str(p),str(backup/p.name))
(b/'a6000_resource_revision/SHARD0_RESET.json').write_text(json.dumps(dict(status='PASSED',backup=str(backup),old_job=80721,time=datetime.datetime.now().astimezone().isoformat()),indent=2)+'\n')
PYCODE
exec "$BASE/launch.sh" "$BASE" fresh4 shard
