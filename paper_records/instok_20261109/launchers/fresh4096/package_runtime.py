from pathlib import Path
import json,hashlib,subprocess,shutil,tarfile,tempfile,shlex
B=Path(__file__).resolve().parent;C=B/'code';S=Path('/space/blocks/mawb_qpanchor1_instok_tokenonly4096_pair_8gpu_20261103_v3_samfix')
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(4*1024*1024),b''):h.update(x)
    return h.hexdigest()
assert not (B/'SUBMISSION_ATTEMPT.json').exists() and not (B/'CODE_MANIFEST.json').exists()
for n in ['DATA_PREFLIGHT','GPU_MODEL_PREFLIGHT','PIPELINE_PREFLIGHT','RECIPE_PREFLIGHT']:
    assert read(B/(n+'.json'))['status']=='PASSED'
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip()
assert not subprocess.check_output(['git','status','--porcelain'],cwd=C,text=True).strip()
for arm in ['fresh','continue']:assert read(B/arm/'configuration.json')['code_sha']==commit
tracked=subprocess.check_output(['git','ls-files','-z'],cwd=C).decode().strip('\0').split('\0')
extras=['canonical_sam_manifest.json','cohort.json','reference_manifest.json','view_manifest.json','comparison_runs.json']+[a+'/'+n for a in ['fresh','continue'] for n in ['configuration.json','code.sha','config.sha']]
manifest={**{'code/'+n:sha(C/n) for n in tracked},**{n:sha(B/n) for n in extras}}
write(B/'runtime_manifest.json',dict(code_sha=commit,files=manifest))
with tempfile.TemporaryDirectory(prefix='instok_tokenonly_pack_') as td:
    root=Path(td)/'payload';root.mkdir();shutil.copytree(C,root/'code',ignore=shutil.ignore_patterns('__pycache__'))
    for n in extras+['runtime_manifest.json']:
        p=root/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(B/n,p)
    archive=Path(td)/'runtime.tar.gz'
    with tarfile.open(archive,'w:gz') as tf:
        for p in sorted(root.iterdir()):tf.add(p,arcname=p.name)
    with tarfile.open(archive) as tf:
        for n,h in manifest.items():assert hashlib.sha256(tf.extractfile(n).read()).hexdigest()==h,n
    digest=sha(archive);name='runtime_'+digest+'.tar.gz';candidates=[str(S/'runtime'/name),str(B/name)]
    for p in candidates:shutil.copyfile(archive,p);assert sha(p)==digest;Path(p).chmod(0o444)
    renderer=read(B/'fresh/configuration.json')['renderer'];launcher=B/'launch_verified.sh'
    launcher.write_text('#!/bin/bash\nset -euo pipefail\nexport GSPLAT_PRECOMPILED_SO='+shlex.quote(renderer)+'\ncd /tmp\nexec /usr/bin/python3 - '+shlex.quote(json.dumps(candidates))+' '+digest+' '+commit+' "$1" "$2" "$3" <<\'PY_VERIFIED_RUNTIME\'\n'+(C/'scripts/verified_runtime_stage.py').read_text()+'\nPY_VERIFIED_RUNTIME\n')
    launcher.chmod(0o755);subprocess.run(['bash','-n',str(launcher)],check=True)
    ns={'__name__':'tokenonly_stage_preflight'};exec(compile((C/'scripts/verified_runtime_stage.py').read_text(),'stage','exec'),ns)
    folder,_=ns['stage'](candidates,digest,commit,local_parent='/tmp/mawb_tokenonly_stage_preflight')
    try:
        for arm in ['fresh','continue']:assert read(folder/arm/'configuration.json')==read(B/arm/'configuration.json')
    finally:shutil.rmtree(folder)
write(B/'CODE_MANIFEST.json',dict(code_sha=commit,files=manifest,archive_sha256=digest,archive_candidates=candidates,launcher_sha256=sha(launcher)))
write(B/'RUNTIME_PREFLIGHT.json',dict(status='PASSED',files=len(manifest),local_staging_all_hashes=True,two_arms_only=True,preserve_jobs=[74571,74840,74910,74911,74912,74841,74842,74843]))
print('Sealed token-only pair',commit,digest,flush=True)
