import fcntl,json,subprocess
from pathlib import Path
r=Path(__file__).resolve().parent
with (r/'SUBMIT.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if (r/'SUBMITTED.json').exists():raise RuntimeError('Already submitted; inspect existing attempt')
    if any((r/'probe').iterdir()):raise RuntimeError('Probe output already exists')
    assert json.loads((r/'CPU_VALIDATION.json').read_text())['status']=='PASSED'
    assert json.loads(Path('/space/mawb/object_query_propagation_v3_20261128/preflight/COMPLETE.json').read_text())['status']=='PASSED'
    subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=r,check=True,stdout=subprocess.DEVNULL)
    job=subprocess.check_output(['sbatch','--parsable',str(r/'multigpu.sbatch')],cwd=r,text=True).strip().split(';')[0]
    value=dict(job_id=job,gpus=8,partitions=['3090','4090'],global_batch=8,optimizer_updates=2,kind='multigpu memory and sync probe',formal_submitted=False)
    (r/'SUBMITTED.json').write_text(json.dumps(value,indent=2)+'\n')
    link=Path('/space/mawb/object_query_propagation_v3_20261128/tensorboard/multigpu_probe')
    if not link.exists() and not link.is_symlink():link.symlink_to(r/'tensorboard/probe')
    print(json.dumps(value))
