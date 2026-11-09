"""Freeze one local Git snapshot and all six independent configurations."""
from pathlib import Path
import json,subprocess,tarfile,tempfile,shutil,hashlib,shlex,ast
B=Path(__file__).resolve().parent;C=B/'code';S=Path('/space/blocks/mawb_'+B.name)
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
assert not (B/'CODE_MANIFEST.json').exists() and not (B/'SUBMISSION_ATTEMPT.json').exists()
for n in ['CPU_INTERVENTION_PREFLIGHT.json','CPU_MODEL_full.json','CPU_MODEL_no_preadaptation.json','CPU_MODEL_no_geometric_anchor.json','CPU_MODEL_no_superpoint_query.json','FOUR_GPU_PREFLIGHT.json']:assert read(B/n)['status']=='PASSED'
arms=list(read(B/'ABLATION_PLAN.json')['variants'])
for name in ['tokengs/models/paper_baseline_ablation.py','scripts/train_paper_baseline_ablation.py','scripts/export_paper_baseline_ablation.py','scripts/paper_baseline_ablation_pipeline.py']:ast.parse((C/name).read_text())
for name in ['scripts/run_paper_baseline_ablation.sh']:subprocess.run(['bash','-n',str(C/name)],check=True)
assert read(B/'ALL_RTX_PREFLIGHT.json')['status']=='PASSED'
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip();assert not subprocess.check_output(['git','status','--porcelain'],cwd=C,text=True).strip()
extras=['cohort.json','reference_manifest.json','view_manifest.json','comparison_runs.json','ALL_RTX_PREFLIGHT.json']
for arm in arms:
 c=read(B/arm/'configuration.json');c.update(code_sha=commit,source_code_sha=commit);write(B/arm/'configuration.json',c)
 (B/arm/'code.sha').write_text(commit+'\n');(B/arm/'config.sha').write_text(sha(B/arm/'configuration.json')+'\n')
 extras += [arm+'/'+n for n in ['configuration.json','code.sha','config.sha']]
 for p in [Path(c['artifact_root']),Path(c['evaluation_workspace_root'])]:p.mkdir(parents=True,exist_ok=True)
tracked=subprocess.check_output(['git','ls-files','-z'],cwd=C).decode().strip('\0').split('\0')
files={'code/'+n:sha(C/n) for n in tracked};files.update({n:sha(B/n) for n in extras})
write(B/'runtime_manifest.json',dict(code_sha=commit,files=files));(S/'runtime').mkdir(parents=True,exist_ok=True);(S/'logs').mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix='instok_paper_ablation_pack_') as td:
 archive=Path(td)/'runtime.tar.gz'
 def select(info):return None if '__pycache__' in Path(info.name).parts else info
 with tarfile.open(archive,'w:gz') as tf:
  tf.add(C,arcname='code',filter=select)
  for n in extras+['runtime_manifest.json']:tf.add(B/n,arcname=n)
 with tarfile.open(archive) as tf:
  for n,d in files.items():assert hashlib.sha256(tf.extractfile(n).read()).hexdigest()==d,n
 digest=sha(archive);name='runtime_'+digest+'.tar.gz';candidates=[str(S/'runtime'/name),str(B/name)]
 for p in candidates:shutil.copyfile(archive,p);assert sha(p)==digest;Path(p).chmod(0o444)
 launcher=B/'launch_verified.sh';c=read(B/arms[0]/'configuration.json')
 launcher.write_text('#!/bin/bash\nset -euo pipefail\nexport GSPLAT_PRECOMPILED_SO='+shlex.quote(c['renderer'])+'\ncd /tmp\nexec /usr/bin/python3 - '+shlex.quote(json.dumps(candidates))+' '+digest+' '+commit+' "$1" "$2" "$3" <<\'PY_VERIFIED_RUNTIME\'\n'+(C/'scripts/verified_runtime_stage.py').read_text()+'\nPY_VERIFIED_RUNTIME\n');launcher.chmod(0o755);subprocess.run(['bash','-n',str(launcher)],check=True)
 ns={'__name__':'cpu_six_ablation_stage'};exec(compile((C/'scripts/verified_runtime_stage.py').read_text(),'bootstrap','exec'),ns)
 folder,_=ns['stage'](candidates,digest,commit,local_parent='/tmp/mawb_paper_ablation_preflight')
 try:
  for arm in arms:assert read(folder/arm/'configuration.json')==read(B/arm/'configuration.json')
 finally:shutil.rmtree(folder)
write(B/'CODE_MANIFEST.json',dict(code_sha=commit,files=files,archive_sha256=digest,archive_candidates=candidates,launcher_sha256=sha(launcher)))
write(B/'RUNTIME_PREFLIGHT.json',dict(status='PASSED',code_sha=commit,arms=arms,local_runtime_stage_all_hashes_verified=True,files=len(files),source_model_and_pipeline_preserved=True,full_baseline_initialization_parity=True,GPU_ablation_smokes_pending=True))
print('SEALED',commit,digest,flush=True)
