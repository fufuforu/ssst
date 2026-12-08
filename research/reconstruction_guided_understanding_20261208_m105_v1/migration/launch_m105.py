"""Single detached task, under an explicit no-duplicate lock. No polling daemon."""
from pathlib import Path
import os,json,subprocess,time,fcntl
R=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1')
assert json.loads((R/'migration/RUNTIME_CUDA_RENDERER.json').read_text())['passed']
assert not (R/'SUBMISSION_M105.json').exists()
guard=(R/'migration/launch.lock').open('x');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy()
for key in ['RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT','PYTHONHOME','LD_LIBRARY_PATH']:env.pop(key,None)
for key in ['TMPDIR','TMP','TEMP']:env[key]=str(R/'runtime/tmp')
env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TORCH_HOME=str(R/'runtime/cache/torch'),XDG_CACHE_HOME=str(R/'runtime/cache'),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
for key,leaf in [('MPLCONFIGDIR','mpl'),('CUDA_CACHE_PATH','cuda'),('TRITON_CACHE_DIR','triton'),('TORCH_EXTENSIONS_DIR','torch_extensions')]:env[key]=str(R/'runtime/cache'/leaf)
for key in ['TMPDIR','TORCH_HOME','XDG_CACHE_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR']:Path(env[key]).mkdir(parents=True,exist_ok=True)
script=R/'pipeline_m105.sh'
lines=['#!/bin/bash','set -euo pipefail',f'cd {R}','sha256sum --check --quiet SOURCE_SHA256SUMS']
dist='python3 runtime.py -- -m torch.distributed.run --standalone --nproc_per_node=8'
lines += [dist+' gpu_gate.py']
for v in ['U0','U1','U2','U3']:lines += [f'{dist} train.py {v} --smoke']
lines += ['python3 runtime.py verify_gate.py']
for v in ['U0','U1','U2','U3']:lines += ['sha256sum --check --quiet SOURCE_SHA256SUMS',f'{dist} train.py {v}',f'{dist} evaluate.py {v}']
lines += ['python3 runtime.py summarize.py','python3 runtime.py publish_snapshot.py']
script.write_text('\n'.join(lines)+'\n')
log=(R/'logs/pipeline_m105.out').open('xb');err=(R/'logs/pipeline_m105.err').open('xb')
p=subprocess.Popen(['python3',str(R/'migration/run_pipeline_m105.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=err,start_new_session=True)
receipt=dict(pid=p.pid,host='3dimage-5',GPUs=8,root=str(R),started_unix=time.time(),mode='single detached pipeline, not a monitoring process',full_model_runtime_gate_verified=False,formal_training_verified=False,source_job_90046_cancelled=True)
(R/'SUBMISSION_M105.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
