"""Submit authorized chains once; perform one bounded scheduler check and stop."""
from pathlib import Path
import datetime,json,subprocess
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'experiments/stage_a2_next_20261124_v1'
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def main():
 assert (DEST/'PREPARED.json').exists() and not (DEST/'SUBMITTED.json').exists() and not (DEST/'SUBMISSION_PROGRESS.json').exists(),'Do not duplicate jobs; inspect partial submission manually'
 assert json.loads((DEST/'CPU_PREFLIGHT.json').read_text())['status']=='PASSED'
 assert 'Ran 5 tests' in (DEST/'ALL_CPU_TESTS.log').read_text() and 'OK' in (DEST/'ALL_CPU_TESTS.log').read_text()
 for name in ['baseline256_fresh4','continue256_epoch8','anchor1024_fresh4']:
  subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=DEST/name,stdout=subprocess.DEVNULL,check=True)
 jobs={};write(DEST/'SUBMISSION_PROGRESS.json',jobs)
 for name in ['baseline256_fresh4','continue256_epoch8','anchor1024_fresh4']:
  jobs[name]={}
  modes=['export','score','report'] if name=='baseline256_fresh4' else ['smoke','train','export','score','report']
  for mode in modes:
   deps=[];previous={'train':'smoke','export':'train','score':'export','report':'score'}.get(mode)
   if previous in jobs[name]:deps.append(jobs[name][previous])
   if mode=='report' and name!='baseline256_fresh4':deps.append(jobs['baseline256_fresh4']['score'])
   cmd=['sbatch','--parsable']
   if deps:cmd+=['--dependency=afterok:'+':'.join(deps),'--kill-on-invalid-dep=yes']
   job=subprocess.check_output(cmd+[str(DEST/name/(mode+'.sbatch'))],text=True,timeout=30).strip().split(';')[0];assert job.isdigit();jobs[name][mode]=job;write(DEST/'SUBMISSION_PROGRESS.json',jobs)
 ids=','.join(job for chain in jobs.values() for job in chain.values())
 receipt=dict(time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),status='ACCEPTED_GPU_UNVERIFIED',jobs=jobs,resources=dict(continue_train='8GPU 3090/4090/A6000;240G;batch8',anchor1024_train='8GPU A6000;300G;batch8',export='4GPU; wide arm A6000; otherwise3090/4090/A6000',score='1GPU full official reconstruction + Context2/Novel4 segmentation',report='CPU'),polling_stopped=True,old_tasks_modified=False,baseline_training_repeated=False)
 write(DEST/'SUBMITTED.json',receipt)
 try:receipt['single_scheduler_check']=subprocess.check_output(['squeue','-j',ids,'-h','-o','%i|%j|%T|%P|%N|%b|%R'],text=True,timeout=25).splitlines()
 except Exception as e:receipt['single_scheduler_check_error']=str(e)
 write(DEST/'SUBMITTED.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
