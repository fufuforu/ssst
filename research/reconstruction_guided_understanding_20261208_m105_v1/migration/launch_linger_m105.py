from pathlib import Path
import os,json,subprocess,time,shutil
R=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1');unit='ugo-m105-20261208-r2'
assert json.loads((R/'migration/SWITCHOVER.json').read_text())['source_job_cancelled']
assert json.loads((R/'migration/DATA_ASSET_VALIDATION.json').read_text())['passed']
linger=subprocess.run(['loginctl','show-user','mawb','-p','Linger'],capture_output=True,text=True,check=True).stdout;assert 'Linger=yes' in linger
oldunit=subprocess.run(['systemctl','--user','show','ugo-m105-20261208.service','-p','ActiveState','-p','MainPID'],capture_output=True,text=True).stdout
assert 'MainPID=0' in oldunit and 'ActiveState=inactive' in oldunit,oldunit
ps=subprocess.run(['ps','-u','mawb','-o','args='],capture_output=True,text=True,check=True).stdout
assert not any('python' in line and ('run_pipeline_m105.py' in line or line.rstrip().endswith('gpu_gate.py')) for line in ps.splitlines())
assert not any((R/'run').glob('*/CHECKPOINT.json'))
archive=R/'migration/failed_launch2';archive.mkdir(exist_ok=False)
for name in ['SUBMISSION_M105.json','PIPELINE_STAGE.json','PIPELINE_EXIT.json','logs/pipeline_m105.err','logs/pipeline_m105.out','migration/ACCEPTANCE_M105.json']:
 p=R/name
 if p.exists():shutil.move(str(p),str(archive/p.name))
envs=dict(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TORCH_HOME=str(R/'runtime/cache/torch'),XDG_CACHE_HOME=str(R/'runtime/cache'),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
for key in ['TMPDIR','TMP','TEMP']:envs[key]=str(R/'runtime/tmp')
for key,leaf in [('MPLCONFIGDIR','mpl'),('CUDA_CACHE_PATH','cuda'),('TRITON_CACHE_DIR','triton'),('TORCH_EXTENSIONS_DIR','torch_extensions')]:envs[key]=str(R/'runtime/cache'/leaf)
command=['systemd-run','--user','--unit='+unit,'--service-type=exec','--working-directory='+str(R),'--property=StandardOutput=append:'+str(R/'logs/pipeline_m105.out'),'--property=StandardError=append:'+str(R/'logs/pipeline_m105.err')]
command += ['--setenv='+k+'='+v for k,v in envs.items()]
command += ['/usr/bin/python3',str(R/'migration/run_pipeline_m105.py')]
subprocess.run(command,cwd=R,check=True)
receipt=dict(unit=unit+'.service',host='3dimage-5',GPUs=8,root=str(R),started_unix=time.time(),source_job_90046_cancelled=True,full_model_GPU_gate_verified=False,formal_training_verified=False,
 mode='user service with account Linger enabled; independent of SSH session; no progress polling',original_linger=False,linger_enabled_for_task=True,restore_linger_after_exit=True,prior_failed_starts=['migration/failed_launch1','migration/failed_launch2'])
(R/'SUBMISSION_M105.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2),flush=True)
