import fcntl,json,subprocess
from pathlib import Path
r=Path(__file__).resolve().parent
with (r/'SUBMIT.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if (r/'SUBMITTED.json').exists():raise RuntimeError('Already submitted; inspect existing attempt')
    if (r/'preflight').exists():raise RuntimeError('Existing preflight output must be preserved')
    assert json.loads((r/'CPU_VALIDATION.json').read_text())['status']=='PASSED'
    subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=r,check=True,stdout=subprocess.DEVNULL)
    job=subprocess.check_output(['sbatch','--parsable',str(r/'preflight.sbatch')],cwd=r,text=True).strip().split(';')[0]
    receipt=dict(job_id=job,kind='learned fixed slot V4 real-data preflight',gpus=1,partition='3090,4090',formal_training_submitted=False)
    (r/'SUBMITTED.json').write_text(json.dumps(receipt,indent=2)+'\n')
    link=Path('/space/mawb/object_query_propagation_v3_20261128/tensorboard/learned_slots_v4')
    if not link.exists() and not link.is_symlink():link.symlink_to(r/'tensorboard')
    print(json.dumps(receipt))
