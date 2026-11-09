"""Submit one authorized Dfresh continuation and dependent four-view evaluation."""
from pathlib import Path
import json,subprocess,datetime,hashlib
B=Path(__file__).resolve().parent;Q=B/'eval';S=Path('/space/blocks/mawb_'+B.name)
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def call(a):return subprocess.check_output(a,text=True,timeout=60).strip()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (B/'SUBMISSION_ATTEMPT.json').exists(),'Never duplicate submission'
for n in ['CPU_PREFLIGHT','RUNTIME_PREFLIGHT','PIPELINE_PREFLIGHT']:assert read(B/(n+'.json'))['status']=='PASSED'
c=read(B/'continue/configuration.json');m=read(B/'CODE_MANIFEST.json')
assert c['source_sha256']=='e2672e1cffc39d45b2a90cb5516a9fa6e03c83fabe8f231f24f4e1e897391a0c'
assert c['context_views']==c['eval_context_views']==4 and c['token_count']==4096
assert c['config']['max_superpoints']==999 and c['cumulative_epochs']==8
assert call(['git','-C',str(B/'code'),'rev-parse','HEAD'])==c['code_sha']==m['code_sha']
assert not call(['git','-C',str(B/'code'),'status','--porcelain'])
for n,digest in m['files'].items():assert sha(B/n)==digest,n
assert sha(B/'launch_verified.sh')==m['launcher_sha256']
for n,digest in read(Q/'PINS.json')['files'].items():assert sha(Q/n)==digest,n
for n,digest in read(Q/'PINS.json')['external'].items():assert sha(Path(n))==digest,n
assert not list((B/'continue/train').iterdir()) and not list((B/'continue/smoke').iterdir())
assert not (Q/'fresh4/CHECKPOINT_BINDING.json').exists()
# GPU smoke must pass before formal training/export. Failed dependencies are cancelled.
specs=[('train_smoke','a6000',4,16,'128G','01:00:00'),('train','a6000',4,16,'128G','96:00:00'),('bind','3090,4090',0,8,'64G','02:00:00'),('eval_smoke','3090,4090',1,4,'64G','03:00:00'),('eval_shard','3090,4090',1,4,'64G','24:00:00'),('eval_merge','3090,4090',0,8,'16G','04:00:00'),('eval_score','3090,4090',1,8,'96G','12:00:00'),('eval_summary','3090,4090',0,2,'4G','01:00:00')]
(S/'logs').mkdir(parents=True,exist_ok=True)
def args(spec):
 stage,partition,gpu,cpu,mem,limit=spec;token='%A_%a' if stage=='eval_shard' else '%j'
 a=['sbatch','--parsable','--nodes=1','--ntasks=1','--no-requeue','--partition='+partition,'--chdir=/tmp','--cpus-per-task='+str(cpu),'--mem='+mem,'--time='+limit,'--job-name=Dfresh4to8_'+stage,'--output='+str(S/'logs'/(stage+'_'+token+'.out')),'--error='+str(S/'logs'/(stage+'_'+token+'.err'))]
 if gpu:a+=['--gres='+('gpu:a6000:' if partition=='a6000' else 'gpu:')+str(gpu)]
 if stage=='eval_shard':a+=['--array=0-3%4']
 return a
def launch(stage):
 if stage in ['train_smoke','train']:return [str(B/'launch_verified.sh'),str(B),'continue','smoke' if stage=='train_smoke' else 'train']
 return [str(Q/'launch.sh'),str(Q),'fresh4','bind' if stage=='bind' else stage.removeprefix('eval_')]
tests=[]
for spec in specs:
 p=subprocess.run(args(spec)+['--test-only']+launch(spec[0]),capture_output=True,text=True,timeout=60)
 tests.append(dict(stage=spec[0],returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));assert p.returncode==0,tests[-1]
write(B/'SLURM_TEST_ONLY.json',dict(status='PASSED',checks=tests))
write(B/'SUBMISSION_ATTEMPT.json',dict(time=datetime.datetime.now().astimezone().isoformat(),source_training_job=75234,new_continuation=True))
jobs=[]
try:
 prev=None
 for spec in specs:
  a=args(spec)+['--hold']
  if prev:a+=['--dependency=afterok:'+str(prev),'--kill-on-invalid-dep=yes']
  a+=launch(spec[0]);job=int(call(a).split(';')[0])
  jobs.append(dict(stage=spec[0],job_id=job,dependency=prev,partition=spec[1],gpus_per_task=spec[2],array_tasks=4 if spec[0]=='eval_shard' else 1,command=a));prev=job
  write(B/'SUBMITTED.json',dict(held=True,jobs=jobs))
 for j in jobs:call(['scontrol','release',str(j['job_id'])])
 write(B/'SUBMITTED.json',dict(held=False,jobs=jobs))
except BaseException as e:
 write(B/'SUBMISSION_ERROR.json',dict(error=repr(e),jobs=jobs,do_not_resubmit=True));raise
status=call(['squeue','-r','-j',','.join(str(j['job_id']) for j in jobs),'-o','%.16i %.32j %.12T %.14P %.14N %R'])
(B/'STATUS_ONCE.txt').write_text(status+'\n')
write(B/'HANDOFF.json',dict(status='ACCEPTED',jobs=jobs,status_once=status,source_training_job=75234,source_sha256=c['source_sha256'],tokens=4096,token_expansion=False,source_epochs=4,epochs_added=4,cumulative_epochs=8,cumulative_updates=8344,train_contexts=4,eval_contexts=4,novel_views=4,target_views=8,superpoints=999,optimizer_reset_once=True,learning_rate=1e-5,train_resources='4xA6000;accum2/global8',eval_resources='4 single-GPU shards3090/4090; one-GPU global score',GPU_smoke_verified=False,polling_stopped=True))
print(status,flush=True)
