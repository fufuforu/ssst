"""Submit only the six authorized independent smoke/train/export/score/summary chains."""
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
for n in ['CPU_INTERVENTION_PREFLIGHT','CPU_MODEL_full','CPU_MODEL_no_preadaptation','CPU_MODEL_no_geometric_anchor','CPU_MODEL_no_superpoint_query','FOUR_GPU_PREFLIGHT','RUNTIME_PREFLIGHT','PIPELINE_PREFLIGHT','ALL_RTX_PREFLIGHT']:assert read(B/(n+'.json'))['status']=='PASSED'
arms=list(read(B/'ABLATION_PLAN.json')['variants']);m=read(B/'CODE_MANIFEST.json')
assert call(['git','-C',str(B/'code'),'rev-parse','HEAD'])==m['code_sha']
assert not call(['git','-C',str(B/'code'),'status','--porcelain'])
for p,d in m['files'].items():assert sha(B/p)==d,p
assert sha(B/'launch_verified.sh')==m['launcher_sha256']
for arm in arms:
 c=read(B/arm/'configuration.json');assert c['code_sha']==m['code_sha'] and c['epochs']==4 and c['updates']==4172
 assert c['context_views']==2 and c['token_count']==1024 and c['config']['max_superpoints']==512
 assert c['world_size']==4 and c['gradient_accumulation_steps']==2 and c['global_batch']==8 and c['source_task_updates']==0
 assert not list((B/arm/'train').iterdir()) and not list((B/arm/'smoke').iterdir())
specs=[('smoke',4,16,'128G','02:00:00'),('train',4,16,'128G','48:00:00'),('export',4,16,'128G','12:00:00'),('score',1,8,'64G','08:00:00'),('summary',0,2,'16G','01:00:00')]
def args(arm,spec):
 mode,gpu,cpu,mem,limit=spec
 a=['sbatch','--parsable','--nodes=1','--ntasks=1','--partition=3090,4090','--no-requeue','--chdir=/tmp','--cpus-per-task='+str(cpu),'--mem='+mem,'--time='+limit,'--job-name=InstTok_abl_allRTX_'+arm+'_'+mode,'--output='+str(S/'logs'/(arm+'_'+mode+'_%j.out')),'--error='+str(S/'logs'/(arm+'_'+mode+'_%j.err'))]
 if gpu:a+=['--gres=gpu:'+str(gpu)]
 return a
checks=[]
for arm in arms:
 for spec in specs:
  p=subprocess.run(args(arm,spec)+['--test-only',str(B/'launch_verified.sh'),str(B),arm,spec[0]],capture_output=True,text=True,timeout=60)
  checks.append(dict(arm=arm,stage=spec[0],returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));assert p.returncode==0,checks[-1]
write(B/'SLURM_TEST_ONLY.json',dict(status='PASSED',checks=checks))
source=read(B/'SOURCE_JOBS_HELD.json');old_ids=','.join(str(j['job_id']) for j in source['jobs'])
old_status=call(['squeue','-h','-j',old_ids,'-o','%i|%T']);assert all(line.endswith('|PENDING') for line in old_status.splitlines()),old_status
call(['scancel',old_ids])
write(B/'SOURCE_JOBS_REPLACED.json',dict(source_job_ids=[j['job_id'] for j in source['jobs']],source_run='/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/instok_baseline4_six_paper_ablations_4gpu_20261108_v3_storagefix',all_source_jobs_pending_before_cancel=True))
write(B/'SUBMISSION_ATTEMPT.json',dict(time=datetime.datetime.now().astimezone().isoformat(),six_user_authorized_arms=True,baseline_reused=True,resource_only_replacement=True,allRTX_user_authorized=True))
jobs=[]
try:
 for arm in arms:
  previous=None
  for spec in specs:
   a=args(arm,spec)+['--hold']
   if previous:a+=['--dependency=afterok:'+str(previous),'--kill-on-invalid-dep=yes']
   a+=[str(B/'launch_verified.sh'),str(B),arm,spec[0]]
   job=int(call(a).split(';')[0]);jobs.append(dict(arm=arm,stage=spec[0],job_id=job,dependency=previous,gpus=spec[1],cpus=spec[2],memory=spec[3],command=a));previous=job
   write(B/'SUBMITTED.json',dict(held=True,jobs=jobs))
 # All arms are independent; each stage has its own same-arm afterok dependency.
 for j in jobs:call(['scontrol','release',str(j['job_id'])])
 write(B/'SUBMITTED.json',dict(held=False,jobs=jobs))
except BaseException as e:
 
 for j in jobs:subprocess.run(['scancel',str(j['job_id'])],check=False,timeout=60)
 write(B/'SUBMISSION_ERROR.json',dict(error=repr(e),jobs=jobs,do_not_resubmit=True));raise
status=call(['squeue','-j',','.join(str(j['job_id']) for j in jobs),'-o','%.12i %.48j %.12T %.12P %.14N %R'])
(B/'STATUS_ONCE.txt').write_text(status+'\n')
write(B/'HANDOFF.json',dict(status='ACCEPTED',jobs=jobs,status_once=status,code_sha=m['code_sha'],baseline_job=74460,baseline_retrained=False,epochs_per_arm=4,updates_per_arm=4172,token_count=1024,context_views=2,max_superpoints=512,train_gpus=4,gradient_accumulation_steps=2,global_batch=8,partitions='3090,4090',allowed_nodes=['3dimage-11','3dimage-12','3dimage-13','3dimage-14','3dimage-17','3dimage-18'],GPU_smoke_verified=False,smoke_updates=132,polling_stopped=True,no_gradient_isolation_ablation=True))
print(status,flush=True)
