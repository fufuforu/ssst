import hashlib
import json
import shutil
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
receipt = root / 'INFERENCE_RESUBMITTED.json'
assert not receipt.exists(), 'Already submitted; inspect existing receipt.'
subprocess.run(['python3', '-m', 'py_compile', str(root / 'capacity.py')], check=True)
failed = root / 'results/infer_scene0_views1.json'
if failed.exists():
    shutil.copy2(failed, failed.with_suffix('.before_nograd_fix.json'))
script = (root / 'capacity.sbatch').read_text()
script = script.replace('capacity-%j.', 'inference-resume-%j.')
script = script.rstrip() + ' --infer-only\n'
(root / 'inference_resume.sbatch').write_text(script)
manifest = root / 'SOURCE_SHA256SUMS'
paths = [line.split(None, 1)[1].strip() for line in manifest.read_text().splitlines()]
paths += ['inference_resume.sbatch', 'test_adjoint_context.py', 'test_capacity.py', 'resume_inference.py']
manifest.write_text(''.join(hashlib.sha256((root / p).read_bytes()).hexdigest() + '  ' + p + '\n' for p in sorted(set(paths))))
subprocess.run(['sha256sum', '--check', str(manifest)], cwd=root, check=True, stdout=subprocess.DEVNULL)
job = subprocess.check_output(['sbatch', '--parsable', str(root / 'inference_resume.sbatch')], text=True).strip().split(';')[0]
record = dict(job=job, parent_job='88220', partition='a6000', gpus=1,
              mode='inference only; preserve completed training capacity results',
              fix='no_grad permits local semantic-lift adjoint; inference_mode did not',
              cpu_tests_passed=3, GPU_execution_verified=False)
record['snapshot'] = subprocess.check_output(['squeue', '-j', job, '-h', '-o', '%i %P %T %N %b %E'], text=True).strip()
record['polling_stopped'] = True
receipt.write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2))
