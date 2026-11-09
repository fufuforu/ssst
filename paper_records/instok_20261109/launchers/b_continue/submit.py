"""Submit only the authorized native4096 fresh4 -> epoch8 continuation chain."""
from pathlib import Path
import json, subprocess, datetime, hashlib
B=Path(__file__).resolve().parent
S=Path('/space/blocks/mawb_'+B.name)

def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def call(args):return subprocess.check_output(args,text=True,timeout=45).strip()

assert not (B/'SUBMISSION_ATTEMPT.json').exists(),'Inspect prior attempt; never duplicate'
for name in ['CPU_PREFLIGHT','RUNTIME_PREFLIGHT']:
 assert read(B/(name+'.json'))['status']=='PASSED'
c=read(B/'continue/configuration.json');m=read(B/'CODE_MANIFEST.json')
assert c['source_sha256']=='2bd9d2f0097981235e92f053cb50c452cbc11831803bc47683f17354716477aa'
assert c['parent_run'].endswith('qpanchor1_instok_tokenonly4096_pair_8gpu_20261103_v3_samfix/fresh')
assert c['world_size']==4 and c['gradient_accumulation_steps']==2 and c['global_batch']==8
assert c['token_count']==4096 and c['context_views']==c['eval_context_views']==2
assert c['source_epochs']==4 and c['epochs']==4 and c['cumulative_epochs']==8
assert c['updates']==4172 and c['max_superpoints']==512 and not c['quality_head']
assert call(['git','-C',str(B/'code'),'rev-parse','HEAD'])==m['code_sha']==c['code_sha']
assert not call(['git','-C',str(B/'code'),'status','--porcelain'])
for name,digest in m['files'].items():assert sha(B/name)==digest,name
assert sha(B/'launch_verified.sh')==m['launcher_sha256']
assert not list((B/'continue/train').iterdir()) and not list((B/'continue/smoke').iterdir())
specs=[('smoke','a6000',4,16,'128G','01:00:00'),
       ('train','a6000',4,16,'128G','96:00:00'),
       ('export','3090,4090',4,16,'128G','12:00:00'),
       ('score','3090,4090',1,8,'64G','04:00:00'),
       ('summary','3090,4090',0,2,'16G','01:00:00')]

def args(spec):
 stage,partition,gpu,cpu,mem,limit=spec
 a=['sbatch','--parsable','--nodes=1','--ntasks=1','--partition='+partition,
    '--no-requeue','--chdir=/tmp','--cpus-per-task='+str(cpu),'--mem='+mem,
    '--time='+limit,'--job-name=InstTok_4096fresh4to8_'+stage,
    '--output='+str(S/'logs'/('continue_'+stage+'_%j.out'))]
 if gpu:a+=['--gres='+('gpu:a6000:' if partition=='a6000' else 'gpu:')+str(gpu)]
 return a

tests=[]
for spec in specs:
 p=subprocess.run(args(spec)+['--test-only',str(B/'launch_verified.sh'),str(B),'continue',spec[0]],
                  stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=45)
 tests.append(dict(stage=spec[0],returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
 assert p.returncode==0,tests[-1]
write(B/'SLURM_TEST_ONLY.json',dict(status='PASSED',checks=tests))
write(B/'SUBMISSION_ATTEMPT.json',dict(time=datetime.datetime.now().astimezone().isoformat(),
      source_training_job=75081,new_continuation=True,replaces_no_jobs=True))
jobs=[]
try:
 previous=None
 for spec in specs:
  command=args(spec)+['--hold']
  if previous:command+=['--dependency=afterok:'+str(previous),'--kill-on-invalid-dep=yes']
  command+=[str(B/'launch_verified.sh'),str(B),'continue',spec[0]]
  job=int(call(command).split(';')[0])
  jobs.append(dict(job_id=job,stage=spec[0],partition=spec[1],gpus=spec[2],cpus=spec[3],
                   memory=spec[4],dependency=previous,command=command));previous=job
  write(B/'SUBMITTED.json',dict(held=True,jobs=jobs))
 for job in jobs:call(['scontrol','release',str(job['job_id'])])
 write(B/'SUBMITTED.json',dict(held=False,jobs=jobs))
except BaseException as error:
 write(B/'SUBMISSION_ERROR.json',dict(error=repr(error),jobs=jobs,do_not_resubmit=True));raise
status=call(['squeue','-j',','.join(str(j['job_id']) for j in jobs),
             '-o','%.12i %.36j %.12T %.14P %.14N %R'])
(B/'STATUS_ONCE.txt').write_text(status+'\n')
write(B/'HANDOFF.json',dict(status='ACCEPTED',jobs=jobs,source_training_job=75081,
      source_sha256=c['source_sha256'],tokens=4096,token_expansion=False,epochs_added=4,
      epochs_total=8,updates_added=4172,updates_total=8344,world_size=4,accumulation=2,
      global_batch=8,train_contexts=2,eval_contexts=2,quality_head=False,
      code_sha=c['code_sha'],runtime_sha256=m['archive_sha256'],
      gpu_smoke_not_yet_checked=True,status_once=status,polling_stopped=True,
      existing75393_75397_unchanged=True))
print(status,flush=True)
