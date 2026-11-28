"""Refresh an idle attempt's source manifest before explicit preflight submission."""
from pathlib import Path
import hashlib,json,tarfile,re
r=Path(__file__).resolve().parent
log=(r/'CPU_TESTS.log').read_text();assert log.rstrip().endswith('OK')
count=int(re.search(r'Ran (\d+) tests',log).group(1))
(r/'CPU_VALIDATION.json').write_text(json.dumps(dict(status='PASSED',tests=count,production_sequence_loss_backward=True,bfloat16_birth_test=True,real_GPU_verified=False,log='CPU_TESTS.log'),indent=2)+'\n')
base=json.loads((r/'B2_SOURCE_BASELINE.json').read_text());original=Path('/space/mawb/object_tracking_formal4ep_1024_20261128')
assert all(hashlib.sha256((original/f).read_bytes()).hexdigest()==h for f,h in base.items())
names=['config.json','node_runtime.py','submit_preflight.py','refresh_snapshot.py','preflight.sbatch','start_tensorboard.sh','DESIGN_ZH.md','README_ZH.md','CONFIG_NOTES.json','DEPENDENCIES.json','ISOLATION_AUDIT.json','CPU_VALIDATION.json','B2_SOURCE_BASELINE.json','sequence_policy.json','construct_sequences.py','REPAIR_88263.json','REPAIR_88264.json']
files=sorted([p for folder in ['b2','streaming_v1','tests','references'] for p in (r/folder).glob('*') if p.is_file() and p.suffix in ['.py','.txt','.json']]+[r/n for n in names])
(r/'SOURCE_SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(r))+'\n' for p in files))
with tarfile.open(r/'source_snapshot_v3.tar.gz','w:gz') as tf:
 for p in files+[r/'SOURCE_SHA256SUMS',r/'CPU_TESTS.log']:tf.add(p,arcname=str(p.relative_to(r)),recursive=False)
print(json.dumps(dict(cpu_tests=count,source_files=len(files),original_B2_unchanged=True)))
