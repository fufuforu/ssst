"""Submit two authorized recoveries, with one bounded scheduler receipt."""
import argparse,json,os,subprocess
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
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--release-rcgg',action='store_true');a=p.parse_args();root=a.root
    ready=read(root/'READY.json');assert ready['status']=='PASSED'
    assert read(root/'CPU_TESTS.json')['status']=='PASSED'
    assert read(root/'CHECKPOINT_AUDIT.json')['status']=='PASSED'
    for kind in (['rcgg'] if a.release_rcgg else ['a2wide','rcgg']):
        subprocess.run(['sha256sum','--check','LAUNCH_SHA256SUMS'],cwd=root/kind,check=True,stdout=subprocess.DEVNULL)
    result=root/('RCGG_FORMAL_SUBMITTED.json' if a.release_rcgg else 'SUBMITTED.json');assert not result.exists(),'Do not duplicate jobs'
    if a.release_rcgg:
        run=root/'rcgg';assert read(run/'B1/smoke/SMOKE_PASSED.json')['status']=='PASSED'
        assert read(run/'B1/PILOT_GATE.json')['status']=='PASSED'
        for rank in range(8):
            assert read(run/f'B1/smoke/RCGG_RENDER_IDENTITY_rank{rank:02d}.json')['status']=='PASSED'
            assert read(run/f'B1/pilot/smoke/RCGG_GRADIENTS_32_rank{rank:02d}.json')['status']=='PASSED'
    with result.open('x') as f:f.write('{"status":"SUBMITTING"}\n')
    jobs={};progress=root/('RCGG_FORMAL_SUBMISSION_PROGRESS.json' if a.release_rcgg else 'SUBMISSION_PROGRESS.json')
    if a.release_rcgg:
        dep=os.environ['SLURM_JOB_ID'];jobs['rcgg']={}
        for mode in ['train','export','score','disabled_export','disabled_score','report']:
            job=sbatch(root/'rcgg'/(mode+'.sbatch'),dep);jobs['rcgg'][mode]=job;dep=job;write(progress,jobs)
    else:
        jobs['a2wide']={};dep=None
        for mode in ['train','export','score','report']:
            job=sbatch(root/'a2wide'/(mode+'.sbatch'),dep);jobs['a2wide'][mode]=job;dep=job;write(progress,jobs)
        jobs['rcgg']={'smoke':sbatch(root/'rcgg/smoke.sbatch')};write(progress,jobs)
    ids=[j for group in jobs.values() for j in group.values()]
    status=subprocess.check_output(['squeue','-j',','.join(ids),'-h','-o','%i|%j|%T|%P|%N|%b|%R'],text=True,timeout=30).splitlines()
    receipt=dict(status='SUBMITTED',time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),jobs=jobs,single_scheduler_check=status,polling_stopped=True,tensorboard=False,rcgg_formal_released=a.release_rcgg,a2wide_resume_from=2250,existing_jobs_modified=False)
    write(result,receipt);print(json.dumps(receipt,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
