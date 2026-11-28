"""One-shot preflight submission only. Never submits formal training."""
import fcntl,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
with (root/'PREFLIGHT_SUBMIT.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if (root/'PREFLIGHT_SUBMITTED.json').exists():raise RuntimeError('Already submitted; inspect receipt rather than replay')
    if (root/'preflight').exists():raise RuntimeError('Existing preflight output; do not overwrite')
    tests=json.loads((root/'CPU_VALIDATION.json').read_text())
    assert tests['status']=='PASSED'
    subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=root,check=True,stdout=subprocess.DEVNULL)
    job=subprocess.check_output(['sbatch','--parsable',str(root/'preflight.sbatch')],cwd=root,text=True).strip().split(';')[0]
    result=dict(job_id=job,kind='real-data GPU preflight only',gpus=1,partition='a6000',root=str(root),formal_submitted=False)
    (root/'PREFLIGHT_SUBMITTED.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
