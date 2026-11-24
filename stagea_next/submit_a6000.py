"""Submit the node15 four-A6000 recovery once and stop after one status check."""
from pathlib import Path
import datetime,json,subprocess
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/stage_a2_anchor1024_a6000_node15_20261124_v2'
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def main():
 assert not (RUN/'SUBMITTED.json').exists() and not (RUN/'SUBMISSION_PROGRESS.json').exists()
 assert json.loads((RUN/'PREPARED.json').read_text())['status']=='PREPARED_NOT_SUBMITTED'
 for f,count in [('CPU_EQUIVALENCE.log',3),('CPU_RECEIPT_TEST.log',1)]:
  t=(RUN/f).read_text();assert f'Ran {count} test' in t and 'OK' in t
 subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=RUN,stdout=subprocess.DEVNULL,check=True)
 jobs={};write(RUN/'SUBMISSION_PROGRESS.json',jobs)
 for mode in ['smoke','train','export','score','report']:
  args=['sbatch','--parsable'];previous={'train':'smoke','export':'train','score':'export','report':'score'}.get(mode)
  deps=[jobs[previous]] if previous else []
  if mode=='report':deps.append('87343') # The original shared semantic256 evaluation.
  if deps:args+=['--dependency=afterok:'+':'.join(deps),'--kill-on-invalid-dep=yes']
  job=subprocess.check_output(args+[str(RUN/(mode+'.sbatch'))],text=True,timeout=25).strip().split(';')[0];assert job.isdigit();jobs[mode]=job;write(RUN/'SUBMISSION_PROGRESS.json',jobs)
 receipt=dict(time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),status='ACCEPTED_GPU_UNVERIFIED',jobs=jobs,node='3dimage-15',partition='a6000',training_gpus=4,accumulation=2,global_batch=8,training_epochs=4,optimizer_updates=4172,resources=dict(smoke='4A6000/192G/2h limit',train='4A6000/192G/96h limit; includes fresh32-step pilot',export='4A6000/192G/24h limit',score='1A6000/64G/24h limit',report='CPU/64G/2h limit'),previous_failure_preserved=True,other_training_jobs_modified=False,polling_stopped=True)
 write(RUN/'SUBMITTED.json',receipt)
 try:receipt['single_scheduler_check']=subprocess.check_output(['squeue','-j',','.join(jobs.values()),'-h','-o','%i|%j|%T|%P|%N|%b|%R'],text=True,timeout=20).splitlines()
 except Exception as e:receipt['single_scheduler_check_error']=str(e)
 write(RUN/'SUBMITTED.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
