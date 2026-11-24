"""Submit two gated training/evaluation chains and a paired report; one status check."""
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
from stagea_refine.common import *
def submit(path,deps=()):
 command=['sbatch','--parsable']
 if deps:command+=['--dependency=afterok:'+':'.join(deps),'--kill-on-invalid-dep=yes']
 return subprocess.check_output(command+[str(path)],text=True,timeout=30).strip().split(';')[0]
def main():
 assert read(RUN/'PREPARED.json')['status']=='SEALED_NOT_SUBMITTED';assert not (RUN/'SUBMISSION_PROGRESS.json').exists(),'Do not duplicate an attempted submission'
 subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=RUN,check=True,stdout=subprocess.DEVNULL)
 jobs={};write(RUN/'SUBMISSION_PROGRESS.json',jobs)
 for arm in ['R1','R2']:
  jobs[arm]={};dep=[]
  for mode in ['smoke','train','export','score']:
   job=submit(RUN/(arm+'_'+mode+'.sbatch'),dep);jobs[arm][mode]=job;dep=[job];write(RUN/'SUBMISSION_PROGRESS.json',jobs)
 baseline_complete=(BASE/'B1/siu3r/FORMAL_COMPLETE.json').exists()
 deps=[jobs['R1']['score'],jobs['R2']['score']]
 if baseline_complete:
  assert read(BASE/'B1/siu3r/FORMAL_COMPLETE.json')['status']=='PASSED' and read(BASE/'B1/siu3r/RESULTS.json')['checkpoint_sha256']==CHECKPOINT_SHA
 else:deps.append('87343')
 jobs['report']=submit(RUN/'report.sbatch',deps);write(RUN/'SUBMISSION_PROGRESS.json',jobs)
 ids=[job for arm in ['R1','R2'] for job in jobs[arm].values()]+[jobs['report']]
 status=subprocess.check_output(['squeue','-j',','.join(ids),'-h','-o','%i|%j|%T|%P|%N|%b|%R'],text=True,timeout=30).splitlines()
 receipt=dict(time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),jobs=jobs,status='SUBMITTED_GPU_UNVERIFIED',single_scheduler_check=status,resources='Each arm:4GPU smoke/train/export,1GPU score;3090/4090/A6000; CPU report',base_retrained=False,source_checkpoint_sha256=CHECKPOINT_SHA,base_epoch=4,refine_steps=1,refiner_epochs=1,old_jobs_modified=False,polling_stopped=True)
 write(RUN/'SUBMITTED.json',receipt);doc=ROOT/'docs/a2_understanding_refine_once_20261124/HANDOFF.md'
 with doc.open('a') as f:f.write('\n## 提交收据\n\n```json\n'+json.dumps(receipt,indent=2,ensure_ascii=False)+'\n```\n\nGPU未验证；已停止轮询，等用户通知完成后再检查。\n')
 write(doc.parent/'SUBMITTED.json',receipt);print(json.dumps(receipt,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
