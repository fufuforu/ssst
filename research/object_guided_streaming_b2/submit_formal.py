# SPDX-License-Identifier: Apache-2.0
"""No automatic formal submission before all correctness gates have passed."""
import json,subprocess
from pathlib import Path

root=Path(__file__).resolve().parent
if (root/'FORMAL_SUBMITTED.json').exists():raise RuntimeError('Do not submit duplicate formal jobs')
for name in ('preflight','preflight_worst_case','short'):
    receipt=json.loads((root/name/'COMPLETE.json').read_text())
    if receipt['status']!='PASSED':raise RuntimeError('Gate failed: '+name)
short=json.loads((root/'short/COMPLETE.json').read_text())
if short['optimizer_steps']<100 or short['world_size']!=4:raise RuntimeError('Require at least 100 actual four-GPU updates')
subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=root,check=True)
result=subprocess.run(['sbatch','--parsable',str(root/'formal.sbatch')],capture_output=True,text=True,check=True)
job=result.stdout.strip().split(';')[0]
snapshot=subprocess.run(['squeue','-j',job,'-h','-o','%i %P %T %N %b %E'],capture_output=True,text=True,check=True)
receipt=dict(job=job,snapshot=snapshot.stdout.strip(),polling_stopped=True,GPU_update_verified=False,
             epochs=4,world_size=4,accumulation=2,global_batch=8,tensorboard=str(root/'tensorboard/formal'))
(root/'FORMAL_SUBMITTED.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
