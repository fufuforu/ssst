import fcntl,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
source=Path('/space/mawb/object_tracking_baselinecoverage_1024_20261128')
with (source/'FORMAL_SUBMIT.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (source/'FORMAL_SUBMITTED.json').exists(),'Refuse duplicate formal submission'
    assert not (root/'FORMAL_SUBMITTED.json').exists(),'Refuse duplicate formal submission'
    assert not (root/'formal').exists(),'Refuse replay of started formal experiment'
    subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=root,check=True,stdout=subprocess.DEVNULL)
    job=subprocess.check_output(['sbatch','--parsable',str(root/'formal.sbatch')],text=True).strip().split(';')[0]
    record=dict(job=job,root=str(root),gpus=8,epochs=4,total_updates=4060,global_batch=8,
        short_quality_gate_waived=True,initialization='fresh; no pilot checkpoint',
        GPU_formal_update_verified=False,validation='final only after final checkpoint')
    def write(path):
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(path)
    write(root/'FORMAL_SUBMITTED.json');write(source/'FORMAL_SUBMITTED.json')
    record.update(snapshot=subprocess.check_output(['squeue','-j',job,'-h','-o','%i %P %T %N %b %E'],text=True).strip(),polling_stopped=True)
    write(root/'FORMAL_SUBMITTED.json');write(source/'FORMAL_SUBMITTED.json')
    print(json.dumps(record,indent=2),flush=True)
