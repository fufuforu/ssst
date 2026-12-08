from pathlib import Path
import json,hashlib,ast
R=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1')
for name in ['TRANSFER_COMPLETE.json','ADAPTATION.json','DATA_ASSET_VALIDATION.json','RUNTIME_CUDA_RENDERER.json']:
 assert json.loads((R/'migration'/name).read_text())['passed']
for name in ['CPU_VALIDATION.json','SHARED_SCOPE_CONTRACT.json','LPIPS_CPU.json']:assert json.loads((R/'validation'/name).read_text())['passed']
p=R/'publish_snapshot.py';s=p.read_text();s=s.replace('research/reconstruction_guided_understanding_20261208_v1','research/reconstruction_guided_understanding_20261208_m105_v1')
s=s.replace("names+=['source'", "names += ['AGENTS.md','SUBMISSION_M105.json','PIPELINE_EXIT.json','migration/ADAPTATION.json','migration/DATA_ASSET_VALIDATION.json','migration/RUNTIME_CUDA_RENDERER.json','migration/TRANSFER_COMPLETE.json','migration/MIGRATION_M105_ZH.md','migration/SWITCHOVER.json','migration/MIGRATION_SUMMARY.json']\nnames += [str(p.relative_to(ROOT)) for p in (ROOT/'migration').glob('*.py')]\nnames+=['source'")
p.write_text(s)
for name in ['PROTOCOL_ZH.md','REFERENCES_ZH.md']:
 p=R/name;p.write_text(p.read_text().replace('/space/mawb/reconstruction_guided_understanding_20261208_v1',str(R)))
experiment=json.loads((R/'EXPERIMENT.json').read_text());experiment.update(root=str(R),host='3dimage-5',launch='direct single8GPU process on105; noSlurm',source_job=90046,GPU_type='RTX3090',migration=True,GPU_environment_verified=True,formal_training_verified=False,github_directory='research/reconstruction_guided_understanding_20261208_m105_v1')
(R/'EXPERIMENT.json').write_text(json.dumps(experiment,indent=2))
files=[]
for root in [R,R/'source',R/'evaluation']:
 for p in (root.glob('*') if root==R else root.rglob('*')):
  if not p.is_file() or '__pycache__' in p.parts:continue
  if p.suffix in ['.py','.md'] or p.name in ['DATA_PROTOCOL.json','OFFICIAL_WEIGHTS.json','LOCAL_PERCEPTUAL_WEIGHTS.json','EXPERIMENT.json']:
   if p.name in ['HANDOFF_ZH.md','PUBLISH.json']:continue
   if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8-sig'))
   files.append(p)
for p in (R/'migration').glob('*.py'):ast.parse(p.read_text());files.append(p)
files=list(set(files))
seal=''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(R))+'\n' for p in sorted(files))
(R/'SOURCE_SHA256SUMS').write_text(seal)
summary=dict(passed=True,source_host='3dimage-cl-new',target_host='3dimage-5',target_root=str(R),source_job_90046='held until switchover',files=json.loads((R/'migration/TRANSFER_COMPLETE.json').read_text())['files'],source_bytes=json.loads((R/'migration/TRANSFER_COMPLETE.json').read_text())['logical_bytes'],algorithm_and_windows_unchanged=True,source_seal_kept='migration/SOURCE_SHA256SUMS_240',target_sealed_files=len(files),target_source_seal_sha256=hashlib.sha256(seal.encode()).hexdigest(),CUDA8_and_Renderer_forward_backward=True,formal_U_GPU_gate=False)
(R/'migration/MIGRATION_SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
