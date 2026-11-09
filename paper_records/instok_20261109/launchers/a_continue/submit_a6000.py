from pathlib import Path
import json,subprocess,hashlib,datetime
B=Path(__file__).resolve().parent;O=B.parent/'qpanchor1_instok_tokenonly4096_pair_8gpu_20261103_v3_samfix';S=Path('/space/blocks/mawb_'+B.name)
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def call(args):return subprocess.check_output(args,text=True,timeout=45).strip()
assert not (B/'SUBMISSION_ATTEMPT.json').exists(),'Never duplicate an existing attempt'
for name in ['CPU_RECIPE_PREFLIGHT','RECIPE_IDENTITY_VS_75085','RUNTIME_PREFLIGHT']:
 assert read(B/(name+'.json'))['status']=='PASSED',name
c=read(B/'continue/configuration.json');m=read(B/'CODE_MANIFEST.json')
assert c['world_size']==4 and c['gradient_accumulation_steps']==2 and c['global_batch']==8
assert c['context_views']==c['eval_context_views']==2 and c['token_count']==4096 and not c['quality_head']
assert c['max_superpoints']==512 and c['updates']==4172 and c['source_epochs']==4
assert call(['git','-C',str(B/'code'),'rev-parse','HEAD'])==m['code_sha']==c['code_sha']
assert not call(['git','-C',str(B/'code'),'status','--porcelain'])
assert sha(B/'continue/configuration.json')==m['files']['continue/configuration.json']
assert sha(B/'launch_verified.sh')==m['launcher_sha256']
assert not list((B/'continue/train').iterdir()) and not list((B/'continue/smoke').iterdir())
for node in c['allowed_nodes']:assert read(B/('NODE_'+node+'_PREFLIGHT.json'))['status']=='PASSED'
for path,digest in read(B/'PROTECTED_RUN_PINS.json').items():assert sha(Path(path))==digest,path
raw=call(['sacct','-j','75085,75086,75087,75088','-X','-n','-P','-o','JobIDRaw,State'])
states={r.split('|')[0]:r.split('|')[1].split()[0] for r in raw.splitlines() if r.split('|')[0].isdigit()}
assert states=={'75085':'FAILED','75086':'CANCELLED','75087':'CANCELLED','75088':'CANCELLED'},states
specs=[('smoke',4,16,'256G','01:00:00'),('train',4,16,'256G','96:00:00'),('export',4,16,'128G','12:00:00'),('score',1,8,'64G','04:00:00'),('summary',0,2,'16G','01:00:00')]
def args(spec):
 stage,gpu,cpu,mem,limit=spec
 a=['sbatch','--parsable','--nodes=1','--ntasks=1','--partition=a6000','--no-requeue','--chdir=/tmp','--cpus-per-task='+str(cpu),'--mem='+mem,'--time='+limit,'--job-name=InstTok_tokcont4_A6000_'+stage,'--output='+str(S/'logs'/('continue_'+stage+'_%j.out'))]
 if gpu:a+=['--gres=gpu:a6000:'+str(gpu)]
 return a
pre=[]
for spec in specs:
 p=subprocess.run(args(spec)+['--test-only',str(B/'launch_verified.sh'),str(B),'continue',spec[0]],capture_output=True,text=True,timeout=45)
 pre.append(dict(stage=spec[0],returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));assert p.returncode==0,pre[-1]
write(B/'SLURM_TEST_ONLY.json',dict(status='PASSED',checks=pre))
write(B/'SUBMISSION_ATTEMPT.json',dict(time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),replaces=[75085,75086,75087,75088],old_states=states,request='四卡跑吧，八卡我感觉等不到'))
jobs=[]
try:
 previous=None
 for spec in specs:
  command=args(spec)+['--hold']
  if previous:command+=['--dependency=afterok:'+str(previous),'--kill-on-invalid-dep=yes']
  command+=[str(B/'launch_verified.sh'),str(B),'continue',spec[0]]
  job=int(call(command).split(';')[0]);jobs.append(dict(job_id=job,stage=spec[0],gpus=spec[1],cpus=spec[2],memory=spec[3],dependency=previous,command=command));previous=job
  write(B/'SUBMITTED.json',dict(held=True,jobs=jobs))
 replacement=dict(status='REPLACED_BY_4GPU_A6000',new_root=str(B),new_jobs=jobs,failed_train_job=75085,original_source_checkpoint=c['source_checkpoint'],source_sha256=c['source_sha256'],old1119_updates_not_recoverable=True,old_artifacts_retained=True,preserved_train_jobs=[74460,74571,75081,75234])
 write(B/'REPLACEMENT.json',replacement);write(O/'continue/SUPERSEDED_BY_A6000.json',replacement)
 for j in jobs:subprocess.run(['scontrol','release',str(j['job_id'])],check=True,timeout=45)
 write(B/'SUBMITTED.json',dict(held=False,jobs=jobs))
except BaseException as error:
 write(B/'SUBMISSION_ERROR.json',dict(error=repr(error),jobs=jobs,do_not_resubmit=True))
 if jobs:subprocess.run(['scancel']+[str(j['job_id']) for j in jobs],timeout=45,check=False)
 raise
# Exactly one bounded acceptance snapshot. No training log polling follows.
status=call(['squeue','-j',','.join(str(j['job_id']) for j in jobs),'-o','%.12i %.40j %.12T %.16N %R'])
(B/'STATUS_ONCE.txt').write_text(status+'\n')
write(B/'HANDOFF.json',dict(status='ACCEPTED',jobs=jobs,partition='a6000',allowed_nodes=c['allowed_nodes'],world_size=4,accumulation=2,global_batch=8,tokens=4096,train_contexts=2,eval_contexts=2,epochs_added=4,epochs_total=8,quality_head=False,code_sha=c['code_sha'],runtime_sha256=m['archive_sha256'],smoke_batch_updates=c['smoke_batch_updates'],smoke_epoch_offsets=c['smoke_epoch_offsets'],GPU_smoke_not_yet_checked=True,old_run=str(O/'continue'),status_once=status,polling_stopped=True))
print(status)
