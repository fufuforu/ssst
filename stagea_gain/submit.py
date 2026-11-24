"""Submit the authorized read-only chain; one scheduler check, then stop."""
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
from stagea_gain.common import *

def main():
    assert (RUN/'PREPARED.json').exists()
    assert not (RUN/'SUBMISSION_PROGRESS.json').exists(),'Submission already attempted; inspect recorded jobs'
    subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=RUN,stdout=subprocess.DEVNULL,check=True)
    jobs={};write(RUN/'SUBMISSION_PROGRESS.json',jobs)
    for mode in ['gpu','regions','report']:
        args=['sbatch','--parsable']
        if mode=='report':args+=['--dependency=afterok:'+':'.join(jobs.values()),'--kill-on-invalid-dep=yes']
        jobs[mode]=subprocess.check_output(args+[str(RUN/(mode+'.sbatch'))],text=True,timeout=30).strip().split(';')[0];write(RUN/'SUBMISSION_PROGRESS.json',jobs)
    status=subprocess.check_output(['squeue','-j',','.join(jobs.values()),'-h','-o','%i|%j|%T|%P|%N|%b|%R'],text=True,timeout=30).splitlines()
    result=dict(time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),jobs=jobs,status='SUBMITTED_GPU_EXECUTION_UNVERIFIED',single_scheduler_check=status,resources=dict(gpu='1 GPU;8 CPU;96GiB RAM;12h limit;3090/4090/A6000',regions='CPU only;8 CPU;48GiB RAM;6h limit',report='CPU only;8 CPU;48GiB RAM;6h limit;afterok GPU+regions'),training=False,existing_jobs_modified=False,polling_stopped=True)
    write(RUN/'SUBMITTED.json',result)
    doc=ROOT/'docs/stage_a_token_gain_mechanisms_20261124/HANDOFF.md'
    with doc.open('a') as f:f.write('\n## 一次提交收据\n\n```json\n'+json.dumps(result,indent=2,ensure_ascii=False)+'\n```\n\n已停止轮询，等用户通知完成后再检查。GPU首步和完整推理尚未验证。\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
