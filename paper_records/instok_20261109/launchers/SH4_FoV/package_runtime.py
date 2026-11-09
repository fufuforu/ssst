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
assert read(B/'CPU_PREFLIGHT.json')['status']=='PASSED'
assert read(B/'REMOTE_IMPORT_PREFLIGHT.json')['status']=='PASSED'
assert read(B/'DESCRIPTOR_PREFLIGHT.json')['status']=='PASSED'
assert 'ALL_GLOBAL_DEPENDENCIES_AND_FULL_CORE_PATHS_PASSED' in (B/'cpu_forward_test.log').read_text()
for p in (C/'scripts').glob('*shfov*.py'):ast.parse(p.read_text())
subprocess.run(['bash','-n',str(C/'scripts/run_instok_shfov.sh')],check=True)
paths=['tokengs/models/dynamic_panoptic_controller.py','tests/test_sh4_child_descriptor.py','scripts/verified_runtime_stage.py','scripts/export_instok_shfov.py','scripts/instok_shfov_pipeline.py','scripts/invoke_shfov_official_evaluator.py','scripts/run_instok_shfov.sh','scripts/score_instok_shfov.py','scripts/shfov_anchor_diagnostics.py','scripts/shfov_official_metrics.py','scripts/shfov_render_contract.py','scripts/train_instok_shfov.py','tests/test_instok_shfov_complete_forward.py','third_party/official_siu3r_native/diff_gaussian_rasterization/__init__.py','tokengs/models/instok_shfov.py','tokengs/rendering/official_fov.py','tokengs/rendering/official_siu3r_cuda.py','tokengs/rendering/official_siu3r_projection.py']
subprocess.run(['git','add']+paths,cwd=C,check=True)
so=next((C/'third_party/official_siu3r_native/diff_gaussian_rasterization').glob('*.so'))
subprocess.run(['git','add','-f',str(so.relative_to(C)),str((so.parent/'libcudart.so.12').relative_to(C))],cwd=C,check=True)
subprocess.run(['git','-c','user.name=Codex','-c','user.email=codex@local','commit','-m','Support SH4 GS86 in real DC-only child descriptor without changing baseline semantics'],cwd=C,check=True)
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip();assert not subprocess.check_output(['git','status','--porcelain'],cwd=C,text=True).strip()
c=read(B/'official/configuration.json');c.update(code_sha=commit,source_code_sha=commit)
c['pinned_files']=[p for p in c['pinned_files'] if p['path'] not in (str(so),str(so.parent/'libcudart.so.12'))]
c['pinned_files'].append(dict(path=str(so),sha256=sha(so)))
c['pinned_files'].append(dict(path=str(so.parent/'libcudart.so.12'),sha256=sha(so.parent/'libcudart.so.12')))
write(B/'official/configuration.json',c);(B/'official/code.sha').write_text(commit+'\n');(B/'official/config.sha').write_text(sha(B/'official/configuration.json')+'\n')
extras=['cohort.json','reference_manifest.json','view_manifest.json','comparison_runs.json','official/configuration.json','official/code.sha','official/config.sha','PROTOCOL.md','CPU_PREFLIGHT.json','NATIVE_BUILD.json','CUDA12_LINK_PREFLIGHT.json','REMOTE_IMPORT_PREFLIGHT.json','DESCRIPTOR_PREFLIGHT.json']
for p in [Path(c['artifact_root']),Path(c['evaluation_workspace_root'])]:p.mkdir(parents=True,exist_ok=True)
tracked=subprocess.check_output(['git','ls-files','-z'],cwd=C).decode().strip('\0').split('\0')
files={'code/'+n:sha(C/n) for n in tracked};files.update({n:sha(B/n) for n in extras})
write(B/'runtime_manifest.json',dict(code_sha=commit,files=files));(S/'runtime').mkdir(parents=True,exist_ok=True);(S/'logs').mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix='instok_shfov_pack_') as td:
 archive=Path(td)/'runtime.tar.gz'
 def select(info):return None if '__pycache__' in Path(info.name).parts else info
 with tarfile.open(archive,'w:gz') as tf:
  tf.add(C,arcname='code',filter=select)
  for n in extras+['runtime_manifest.json']:tf.add(B/n,arcname=n)
 with tarfile.open(archive) as tf:
  for n,d in files.items():assert hashlib.sha256(tf.extractfile(n).read()).hexdigest()==d,n
 digest=sha(archive);name='runtime_'+digest+'.tar.gz';candidates=[str(S/'runtime'/name),str(B/name)]
 for p in candidates:shutil.copyfile(archive,p);assert sha(p)==digest;Path(p).chmod(0o444)
 launcher=B/'launch_verified.sh'
 launcher.write_text('#!/bin/bash\nset -euo pipefail\nexport GSPLAT_PRECOMPILED_SO='+shlex.quote(c['renderer'])+'\ncd /tmp\nexec /usr/bin/python3 - '+shlex.quote(json.dumps(candidates))+' '+digest+' '+commit+' "$1" "$2" "$3" <<\'PY_VERIFIED_RUNTIME\'\n'+(C/'scripts/verified_runtime_stage.py').read_text()+'\nPY_VERIFIED_RUNTIME\n');launcher.chmod(0o755);subprocess.run(['bash','-n',str(launcher)],check=True)
 ns={'__name__':'cpu_shfov_stage'};exec(compile((C/'scripts/verified_runtime_stage.py').read_text(),'bootstrap','exec'),ns)
 folder,_=ns['stage'](candidates,digest,commit,local_parent='/tmp/mawb_shfov_preflight')
 try:assert read(folder/'official/configuration.json')==c
 finally:shutil.rmtree(folder)
write(B/'CODE_MANIFEST.json',dict(code_sha=commit,files=files,archive_sha256=digest,archive_candidates=candidates,launcher_sha256=sha(launcher)))
write(B/'RUNTIME_PREFLIGHT.json',dict(status='PASSED',code_sha=commit,local_runtime_stage_all_hashes_verified=True,files=len(files),initialization_parity=True,GPU_smoke_pending=True))
print('SEALED',commit,digest,flush=True)
