import datetime,subprocess
from common import BASE,ARTIFACT,read,write,verify

def call(args):return subprocess.check_output(args,text=True,timeout=60).strip()
def main():
 verify();assert read(BASE/'CPU_PREFLIGHT.json')['status']=='PASSED';assert read(BASE/'OFFICIAL_CPU_IMPORT.json')['status']=='PASSED'
 assert not (BASE/'SUBMISSION_ATTEMPT.json').exists(),'Do not duplicate this experiment'
 logs=ARTIFACT/'logs';logs.mkdir(parents=True,exist_ok=True)
 # Four single-GPU workers at most; no DDP sync is required for frozen feature extraction.
 specs=[('smoke',1,4,'64G','03:00:00',1),('cache',1,4,'64G','48:00:00',4),('merge_cache',0,4,'16G','02:00:00',1),('fit',0,4,'64G','24:00:00',1),('export',1,4,'48G','24:00:00',4),('merge_export',0,2,'8G','01:00:00',1),('score',1,8,'128G','24:00:00',1),('summary',0,2,'8G','01:00:00',1)]
 def cmd(spec):
  stage,gpu,cpu,mem,limit,array=spec;token='%A_%a' if array>1 else '%j'
  args=['sbatch','--parsable','--nodes=1','--ntasks=1','--no-requeue','--partition=3090,4090','--chdir=/tmp','--cpus-per-task='+str(cpu),'--mem='+mem,'--time='+limit,'--job-name=a8_TokenGS_'+stage,'--output='+str(logs/(stage+'_'+token+'.out')),'--error='+str(logs/(stage+'_'+token+'.err'))]
  if gpu:args+=['--gres=gpu:'+str(gpu)]
  if array>1:args+=['--array=0-3%4']
  return args
 dry=[]
 for spec in specs:
  result=subprocess.run(cmd(spec)+['--test-only',str(BASE/'launch.sh'),str(BASE),spec[0]],text=True,capture_output=True,timeout=60);dry.append(dict(stage=spec[0],returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));assert result.returncode==0,dry[-1]
 write(BASE/'SLURM_TEST_ONLY.json',dry)
 write(BASE/'SUBMISSION_ATTEMPT.json',dict(time=datetime.datetime.now().astimezone().isoformat(),authorization='User requested quality head on a=1024x4ep->4096x4ep, previous best C8_Cal recipe; original backbone frozen; paired evaluation included'))
 jobs=[]
 try:
  for spec in specs:
   args=cmd(spec)+['--hold']
   if jobs:args+=['--dependency=afterok:'+str(jobs[-1]['job_id']),'--kill-on-invalid-dep=yes']
   args+=[str(BASE/'launch.sh'),str(BASE),spec[0]];job=int(call(args).split(';')[0]);jobs.append(dict(stage=spec[0],job_id=job,gpus_per_task=spec[1],array_tasks=spec[5],cpus=spec[2],memory=spec[3],command=args));write(BASE/'SUBMITTED.json',dict(jobs=jobs,held=True))
  for job in jobs:call(['scontrol','release',str(job['job_id'])])
  write(BASE/'SUBMITTED.json',dict(jobs=jobs,held=False))
 except BaseException as error:
  for job in jobs:subprocess.run(['scancel',str(job['job_id'])],check=False,timeout=60)
  write(BASE/'SUBMISSION_ERROR.json',dict(error=repr(error),jobs=jobs));raise
 ids=','.join(str(j['job_id']) for j in jobs);status=call(['squeue','-r','-j',ids,'-o','%.16i %.30j %.12T %.14N %.10b %R']);(BASE/'STATUS_ONCE.txt').write_text(status+'\n')
 write(BASE/'HANDOFF.json',dict(status='ACCEPTED',jobs=jobs,status_once=status,partitions='3090,4090',parallel_gpu_workers=4,allowed_nodes=read(BASE/'configuration.json')['allowed_nodes'],gpu_forward_verified=False,head_training_verified=False,backbone_updates=0,polling_stopped=True))
 print(status,flush=True)
if __name__=='__main__':main()
