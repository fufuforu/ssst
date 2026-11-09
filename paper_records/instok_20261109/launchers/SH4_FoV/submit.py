from pathlib import Path
import subprocess,json,datetime,hashlib
B=Path(__file__).resolve().parent;S=Path('/space/blocks/mawb_'+B.name)
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def call(args):return subprocess.check_output(args,text=True,timeout=60).strip()
assert not (B/'SUBMISSION_ATTEMPT.json').exists(),'Never duplicate submission'
for n in ['CPU_PREFLIGHT','RUNTIME_PREFLIGHT','CUDA12_LINK_PREFLIGHT','REMOTE_IMPORT_PREFLIGHT','DESCRIPTOR_PREFLIGHT']:assert read(B/(n+'.json'))['status']=='PASSED'
m=read(B/'CODE_MANIFEST.json');assert call(['git','-C',str(B/'code'),'rev-parse','HEAD'])==m['code_sha']
assert not call(['git','-C',str(B/'code'),'status','--porcelain'])
for p,d in m['files'].items():assert sha(B/p)==d,p
assert sha(B/'launch_verified.sh')==m['launcher_sha256']
c=read(B/'official/configuration.json');assert c['code_sha']==m['code_sha'] and c['epochs']==4 and c['updates']==4172
assert c['context_views']==2 and c['token_count']==1024 and c['config']['max_superpoints']==512
assert c['world_size']==4 and c['gradient_accumulation_steps']==2 and c['global_batch']==8 and c['source_task_updates']==0
assert not list((B/'official/train').iterdir()) and not list((B/'official/smoke').iterdir())
specs=[('smoke',4,16,'128G','02:00:00'),('train',4,16,'128G','48:00:00'),('export',4,16,'128G','12:00:00'),('score',1,8,'96G','18:00:00'),('summary',0,2,'8G','01:00:00')]
def args(spec):
 mode,gpu,cpu,mem,limit=spec
 a=['sbatch','--parsable','--nodes=1','--ntasks=1','--partition=3090,4090,a6000','--exclude=3dimage-11,3dimage-12,3dimage-17,3dimage-18','--no-requeue','--chdir=/tmp','--cpus-per-task='+str(cpu),'--mem='+mem,'--time='+limit,'--job-name=InstTok1024_SH4FoV_GS86_'+mode,'--output='+str(S/'logs'/(mode+'_%j.out')),'--error='+str(S/'logs'/(mode+'_%j.err'))]
 if gpu:a+=['--gres=gpu:'+str(gpu)]
 return a
checks=[]
for spec in specs:
 p=subprocess.run(args(spec)+['--test-only',str(B/'launch_verified.sh'),str(B),'official',spec[0]],capture_output=True,text=True,timeout=60)
 checks.append(dict(stage=spec[0],returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));assert p.returncode==0,checks[-1]
write(B/'SLURM_TEST_ONLY.json',dict(status='PASSED',checks=checks))
write(B/'SUBMISSION_ATTEMPT.json',dict(time=datetime.datetime.now().astimezone().isoformat(),user_authorized_SH4_FoV_1024token2view4epoch=True,official25coeff_effective16=True))
jobs=[]
try:
 for spec in specs:
  a=args(spec)+['--hold']
  previous=jobs[-1]['job_id'] if jobs else None
  if previous:a+=['--dependency=afterok:'+str(previous),'--kill-on-invalid-dep=yes']
  a+=[str(B/'launch_verified.sh'),str(B),'official',spec[0]]
  job=int(call(a).split(';')[0]);jobs.append(dict(stage=spec[0],job_id=job,dependency=previous,gpus=spec[1],cpus=spec[2],memory=spec[3],command=a));write(B/'SUBMITTED.json',dict(held=True,jobs=jobs))
 for j in jobs:call(['scontrol','release',str(j['job_id'])])
 write(B/'SUBMITTED.json',dict(held=False,jobs=jobs))
except BaseException as e:
 for j in jobs:subprocess.run(['scancel',str(j['job_id'])],check=False,timeout=60)
 write(B/'SUBMISSION_ERROR.json',dict(error=repr(e),jobs=jobs,do_not_resubmit=True));raise
status=call(['squeue','-j',','.join(str(j['job_id']) for j in jobs),'-o','%.12i %.36j %.12T %.18P %.14N %R'])
(B/'STATUS_ONCE.txt').write_text(status+'\n')
write(B/'HANDOFF.json',dict(status='ACCEPTED',jobs=jobs,status_once=status,code_sha=m['code_sha'],train_gpus=4,gradient_accumulation_steps=2,global_batch=8,epochs=4,updates=4172,token_count=1024,context_views=2,configured_SH4=True,effective_SH3=True,partitions='3090,4090,a6000',GPU_smoke_verified=False,polling_stopped=True))
print(status,flush=True)
