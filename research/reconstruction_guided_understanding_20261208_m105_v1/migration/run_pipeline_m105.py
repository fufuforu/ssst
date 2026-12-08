"""Sequential foreground pipeline runner. Waits for stages; never polls jobs."""
from pathlib import Path
import subprocess,json,time,os,traceback
R=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1')
def write(name,obj):
 p=R/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2));t.replace(p)
dist=['python3','runtime.py','--','-m','torch.distributed.run','--standalone','--nproc_per_node=8']
stages=[('runtime_gate',dist+['gpu_gate.py'])]
stages += [(v+'_smoke',dist+['train.py',v,'--smoke']) for v in ['U0','U1','U2','U3']]
stages += [('verify_gate',['python3','runtime.py','verify_gate.py'])]
for v in ['U0','U1','U2','U3']:stages += [(v+'_train',dist+['train.py',v]),(v+'_evaluate',dist+['evaluate.py',v])]
stages += [('summarize',['python3','runtime.py','summarize.py']),('publication_snapshot',['python3','runtime.py','publish_snapshot.py'])]
stage=None;start=time.time()
try:
 for stage,command in stages:
  subprocess.run(['sha256sum','--check','--quiet','SOURCE_SHA256SUMS'],cwd=R,check=True)
  write('PIPELINE_STAGE.json',dict(stage=stage,status='STARTED',unix=time.time(),command=command,pid=os.getpid()))
  subprocess.run(command,cwd=R,check=True)
  write('PIPELINE_STAGE.json',dict(stage=stage,status='COMPLETED',unix=time.time(),pid=os.getpid()))
 write('PIPELINE_EXIT.json',dict(status='COMPLETED',exit_code=0,seconds=time.time()-start))
except BaseException:
 write('PIPELINE_EXIT.json',dict(status='FAILED',stage=stage,seconds=time.time()-start,traceback=traceback.format_exc()));raise

finally:
 # Restore original account lifecycle after this one authorized task exits.
 restore=subprocess.run(['loginctl','disable-linger','mawb'],capture_output=True,text=True)
 write('migration/LINGER_RESTORE.json',dict(returncode=restore.returncode,restored_original_no=restore.returncode==0,stderr=restore.stderr,unix=time.time()))
