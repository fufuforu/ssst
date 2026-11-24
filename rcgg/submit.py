"""Submit smoke first; only successful GPU gates can submit formal training.
No status polling, automatic retries, or additional trained arms.
"""
import argparse,json,subprocess,os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sbatch(path,dep=None):
    args=['sbatch','--parsable']
    if dep:args+=['--dependency=afterok:'+dep,'--kill-on-invalid-dep=yes']
    return subprocess.check_output(args+[str(path)],text=True).strip().split(';')[0]

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--release',action='store_true');a=p.parse_args();run=a.run
    subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=run,stdout=subprocess.DEVNULL,check=True)
    assert read(run/'reports/CPU_PREFLIGHT.json')['status']=='CPU_PASSED_GPU_PENDING'
    assert read(run/'reports/UNIT_TESTS.json')['status']=='PASSED'
    target=run/('FORMAL_SUBMITTED.json' if a.release else 'SMOKE_SUBMITTED.json')
    # Exclusive creation before sbatch prevents duplicate submission on repeated invocation.
    with target.open('x') as f:f.write(json.dumps(dict(status='SUBMITTING')))
    jobs={};progress=run/('FORMAL_SUBMISSION_PROGRESS.json' if a.release else 'SMOKE_SUBMISSION_PROGRESS.json')
    if a.release:
        assert read(run/'B1/smoke/SMOKE_PASSED.json')['status']=='PASSED'
        assert read(run/'B1/PILOT_GATE.json')['status']=='PASSED'
        for rank in range(8):
            assert read(run/f'B1/pilot/smoke/RCGG_GRADIENTS_32_rank{rank:02d}.json')['status']=='PASSED'
            assert read(run/f'B1/smoke/RCGG_RENDER_IDENTITY_rank{rank:02d}.json')['status']=='PASSED'
        dep=os.environ['SLURM_JOB_ID']
        for mode in ['train','export','score','disabled_export','disabled_score','report']:
            jobs[mode]=sbatch(run/(mode+'.sbatch'),dep);dep=jobs[mode];write(progress,jobs)
    else:
        jobs['smoke']=sbatch(run/'smoke.sbatch');write(progress,jobs)
    status=subprocess.check_output(['squeue','-j',','.join(jobs.values()),'-h','-o','%i|%j|%T|%P|%N|%b|%R'],text=True,timeout=30).splitlines()
    result=dict(status='SUBMITTED',time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),jobs=jobs,single_scheduler_check=status,polling_stopped=True,formal_training_released=a.release,gpu_validation='PASSED' if a.release else 'PENDING',training_epochs=4)
    write(target,result);print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
