from pathlib import Path
import json,hashlib,subprocess,tarfile,tempfile,shutil,shlex
B=Path(__file__).resolve().parent
C=B/'code'
S=Path('/space/blocks/mawb_'+B.name)

def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()

assert not (B/'SUBMISSION_ATTEMPT.json').exists() and not (B/'CODE_MANIFEST.json').exists()
assert read(B/'CPU_PREFLIGHT.json')['status']=='PASSED'
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip()
assert not subprocess.check_output(['git','status','--porcelain'],cwd=C,text=True).strip()
cfg=read(B/'continue/configuration.json')
cfg.update(code_sha=commit,source_code_sha=commit)
write(B/'continue/configuration.json',cfg)
(B/'continue/code.sha').write_text(commit+'\n')
(B/'continue/config.sha').write_text(sha(B/'continue/configuration.json')+'\n')
tracked=subprocess.check_output(['git','ls-files','-z'],cwd=C).decode().strip('\0').split('\0')
extras=['canonical_sam_manifest.json','cohort.json','reference_manifest.json','view_manifest.json',
        'comparison_runs.json','continue/configuration.json','continue/code.sha','continue/config.sha']
manifest={'code/'+n:sha(C/n) for n in tracked}
manifest.update({n:sha(B/n) for n in extras})
write(B/'runtime_manifest.json',dict(code_sha=commit,files=manifest))
for path in [S/'runtime',S/'logs',Path(cfg['evaluation_workspace_root']),Path(cfg['artifact_root'])]:
 path.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory(prefix='instok4096_epoch8_pack_') as td:
 archive=Path(td)/'runtime.tar.gz'
 def select(info):return None if '__pycache__' in Path(info.name).parts else info
 with tarfile.open(archive,'w:gz') as tf:
  tf.add(C,arcname='code',filter=select)
  for name in extras+['runtime_manifest.json']:tf.add(B/name,arcname=name)
 with tarfile.open(archive) as tf:
  for name,digest in manifest.items():assert hashlib.sha256(tf.extractfile(name).read()).hexdigest()==digest,name
 digest=sha(archive);name='runtime_'+digest+'.tar.gz'
 candidates=[str(S/'runtime'/name),str(B/name)]
 for path in candidates:
  shutil.copyfile(archive,path);assert sha(path)==digest;Path(path).chmod(0o444)
 launcher=B/'launch_verified.sh'
 launcher.write_text('#!/bin/bash\nset -euo pipefail\nexport GSPLAT_PRECOMPILED_SO='+shlex.quote(cfg['renderer'])+'\ncd /tmp\nexec /usr/bin/python3 - '+shlex.quote(json.dumps(candidates))+' '+digest+' '+commit+' "$1" "$2" "$3" <<\'PY_VERIFIED_RUNTIME\'\n'+(C/'scripts/verified_runtime_stage.py').read_text()+'\nPY_VERIFIED_RUNTIME\n')
 launcher.chmod(0o755)
 subprocess.run(['bash','-n',str(launcher)],check=True)
 ns={'__name__':'new_epoch8_runtime_preflight'}
 exec(compile((C/'scripts/verified_runtime_stage.py').read_text(),'stage','exec'),ns)
 folder,_=ns['stage'](candidates,digest,commit,local_parent='/tmp/mawb_epoch8_stage_preflight')
 try:assert read(folder/'continue/configuration.json')==cfg
 finally:shutil.rmtree(folder)
write(B/'CODE_MANIFEST.json',dict(code_sha=commit,files=manifest,archive_sha256=digest,
      archive_candidates=candidates,launcher_sha256=sha(B/'launch_verified.sh')))
write(B/'RUNTIME_PREFLIGHT.json',dict(status='PASSED',files=len(manifest),local_staging_all_hashes=True,
      GPU_gate_pending=True,source_training_job=75081))
print('SEALED',commit,digest,flush=True)
