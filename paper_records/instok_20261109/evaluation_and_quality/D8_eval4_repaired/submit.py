import subprocess,datetime
from support import BASE,read,write,verify_run

def call(args):return subprocess.check_output(args,text=True,timeout=60).strip()
def main():
 assert read(BASE/'CPU_PREFLIGHT.json')['status']=='PASSED'
 assert not (BASE/'SUBMISSION_ATTEMPT.json').exists(),'Never duplicate a submission'
 cfg=read(BASE/'fresh4/EVAL_CONFIG.json');from pathlib import Path
 logs=Path(cfg['artifact_root'])/'logs';logs.mkdir(parents=True,exist_ok=True)
 specs=[('smoke_score',1,8,'96G','02:00:00',1),('shard',1,4,'64G','24:00:00',4),('merge',0,8,'16G','03:00:00',1),('score',1,8,'128G','24:00:00',1),('summary',0,2,'8G','01:00:00',1)]
 def cmd(spec):
  stage,gpu,cpu,mem,limit,array=spec;token='%A_%a' if array>1 else '%j';args=['sbatch','--parsable','--nodes=1','--ntasks=1','--no-requeue','--partition=3090,4090','--chdir=/tmp','--cpus-per-task='+str(cpu),'--mem='+mem,'--time='+limit,'--job-name=D8_eval4_fix_'+stage,'--output='+str(logs/(stage+'_'+token+'.out')),'--error='+str(logs/(stage+'_'+token+'.err'))]
  if gpu:args+=['--gres=gpu:'+str(gpu)]
  if array>1:args+=['--array=0-3%4']
  return args
 dry=[]
 for spec in specs:
  r=subprocess.run(cmd(spec)+['--test-only',str(BASE/'launch.sh'),str(BASE),'fresh4',spec[0]],text=True,capture_output=True,timeout=60);dry.append(dict(stage=spec[0],returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));assert r.returncode==0,dry[-1]
 write(BASE/'SLURM_TEST_ONLY.json',dry);write(BASE/'SUBMISSION_ATTEMPT.json',dict(time=datetime.datetime.now().astimezone().isoformat(),authorization='User authorized repair and resubmit D evaluation; no training',previous_failed_job=77160));jobs=[]
 try:
  for spec in specs:
   args=cmd(spec)+['--hold']
   if jobs:args+=['--dependency=afterok:'+str(jobs[-1]['job_id']),'--kill-on-invalid-dep=yes']
   args += [str(BASE/'launch.sh'),str(BASE),'fresh4',spec[0]];job=int(call(args).split(';')[0]);jobs.append(dict(stage=spec[0],job_id=job,gpus_per_task=spec[1],array_tasks=spec[5],command=args));write(BASE/'SUBMITTED.json',dict(jobs=jobs,held=True))
  for j in jobs:call(['scontrol','release',str(j['job_id'])])
  write(BASE/'SUBMITTED.json',dict(jobs=jobs,held=False))
 except BaseException as error:
  for j in jobs:subprocess.run(['scancel',str(j['job_id'])],check=False,timeout=60)
  write(BASE/'SUBMISSION_ERROR.json',dict(error=repr(error),jobs=jobs));raise
 ids=','.join(str(j['job_id']) for j in jobs);status=call(['squeue','-r','-j',ids,'-o','%.16i %.30j %.12T %.14N %.10b %R']);(BASE/'STATUS_ONCE.txt').write_text(status+'\n');write(BASE/'HANDOFF.json',dict(status='ACCEPTED',jobs=jobs,status_once=status,polling_stopped=True,training_submitted=False,gpu_rescoring_verified=False,allowed_nodes=['3dimage-'+str(i) for i in [11,12,13,14,17,18]]));print(status,flush=True)
if __name__=='__main__':main()
