from pathlib import Path
import json,subprocess,datetime,hashlib
B=Path(__file__).resolve().parent;S=Path('/space/blocks/mawb_qpanchor1_instok_numericfix_20261102_v4')
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def call(args):return subprocess.check_output(args,text=True,timeout=45).strip()
assert not (B/'SUBMISSION_ATTEMPT.json').exists(),'Existing submission attempt; inspect, never duplicate'
for n in ['NUMERIC_FIX_PREFLIGHT','ASSET_GATE_PREFLIGHT','PIPELINE_PREFLIGHT','SOURCE_RECIPE_PREFLIGHT','GPU_BACKWARD_PREFLIGHT','RUNTIME_PREFLIGHT','NODE_3dimage-13_PREFLIGHT','NODE_3dimage-14_PREFLIGHT']:
 assert read(B/(n+'.json'))['status']=='PASSED',n
assert read(B/'TENSORBOARD_REGISTRATION.json')['status']=='CONFIGURATION_HTTP_VERIFIED'
cfg=read(B/'adapted/configuration.json');code=call(['git','-C',str(B/'code'),'rev-parse','HEAD']);assert code==cfg['code_sha'] and not call(['git','-C',str(B/'code'),'status','--porcelain'])
assert read(Path(cfg['adaptation_receipt']))['status']=='PASSED'
assert cfg['adaptation_code_sha']=='ae0217b6249ce9a084ac2140dac4e161abcf676d'
assert not list((B/'adapted').glob('STARTED_*')) and not list((B/'adapted/train').glob('*.pt'))
assert cfg['smoke_offsets']==list(range(130))+[1391,4171]
resources=[('smoke',8,32,'256G','02:00:00'),('train',8,32,'256G','24:00:00'),('export',4,16,'128G','08:00:00'),('score',1,8,'64G','04:00:00'),('summary',0,2,'16G','01:00:00')]
def args_for(spec,hold=False,test=False):
 mode,gpu,cpu,mem,time=spec;args=['sbatch','--parsable','--nodes=1','--ntasks=1','--no-requeue','--partition=3090,4090,a6000','--exclude=3dimage-11,3dimage-12,3dimage-17,3dimage-18','--chdir=/tmp','--cpus-per-task='+str(cpu),'--mem='+mem,'--time='+time,'--job-name=QP_InstTok_fix_'+mode,'--output='+str(S/'logs'/('adapted_'+mode+'_%j.out'))]
 if gpu:args+=['--gres=gpu:'+str(gpu)]
 if hold:args+=['--hold']
 if test:args+=['--test-only']
 return args
checks=[]
for spec in resources:
 mode=spec[0];p=subprocess.run(args_for(spec,test=True)+[str(B/'launch_verified.sh'),str(B),'adapted',mode],capture_output=True,text=True,timeout=45);checks.append(dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));assert p.returncode==0,checks[-1]
write(B/'SLURM_TEST_ONLY.json',dict(status='PASSED',checks=checks))
write(B/'SUBMISSION_ATTEMPT.json',dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),code_sha=code,reuse_completed_pretrain=74090,repair_failed_train=74435,old_runs_preserved=True))
jobs=[]
try:
 for spec in resources:
  mode=spec[0];args=args_for(spec,hold=True);deps=[]
  if jobs:deps=['afterok:'+str(jobs[-1]['job_id'])];args+=['--dependency='+','.join(deps),'--kill-on-invalid-dep=yes']
  args+=[str(B/'launch_verified.sh'),str(B),'adapted',mode];job=int(call(args).split(';')[0]);record=dict(job_id=job,mode=mode,gpus=spec[1],cpus=spec[2],mem=spec[3],time_limit=spec[4],dependencies=deps,args=args);jobs.append(record);write(B/'SUBMITTED.json',dict(jobs=jobs,held=True));print(json.dumps(record),flush=True)
 for job in jobs:subprocess.run(['scontrol','release',str(job['job_id'])],check=True,timeout=45)
 write(B/'SUBMITTED.json',dict(jobs=jobs,held=False))
except BaseException as e:write(B/'SUBMISSION_ERROR.json',dict(error=repr(e),jobs=jobs,do_not_resubmit=True));raise
status=call(['squeue','-j',','.join(str(j['job_id']) for j in jobs),'-o','%.10i %.26j %.12T %.14N %R']);(B/'STATUS_ONCE.txt').write_text(status+'\n');print(status,flush=True)
write(B/'HANDOFF.json',dict(status='ACCEPTED',jobs=jobs,code_sha=code,runtime_sha256=read(B/'CODE_MANIFEST.json')['archive_sha256'],reuse_completed_pretrain=74090,adaptation_receipt=cfg['adaptation_receipt'],adaptation_checkpoint_sha256=read(Path(cfg['adaptation_receipt']))['checkpoint_sha256'],old_failed_run=cfg['numeric_repair_parent_run'],allowed_nodes=cfg['allowed_nodes'],smoke_updates=132,full_train_updates=4172,GPU_single_batch_backward_passed=True,GPU_continuous_8rank_gate_verified=False,status_once=status,polling_stopped=True))
old=Path(cfg['numeric_repair_parent_run']).parent;write(old/'NUMERIC_REPAIR_REPLACEMENT.json',dict(active_root=str(B),active_jobs=[j['job_id'] for j in jobs],failed_train=74435,completed_pretrain_reused=74090,original_artifacts_preserved=True))
