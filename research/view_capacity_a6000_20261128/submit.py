import json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
assert not (root/'SUBMITTED.json').exists()
assert 'Ran 2 tests' in (root/'CPU_TESTS.log').read_text() and '\nOK\n' in (root/'CPU_TESTS.log').read_text()
subprocess.run(['python3','-m','py_compile',str(root/'capacity.py'),str(root/'prepare.py'),str(root/'node_runtime.py')],check=True)
subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=root,check=True,stdout=subprocess.DEVNULL)
job=subprocess.check_output(['sbatch','--parsable',str(root/'capacity.sbatch')],text=True).strip().split(';')[0]
record=dict(job=job,gpus=1,partition='a6000',node_constraint=None,
    experiment='Real-data view capacity: full single-GPU AdamW training and streaming inference',
    train_max_tested=32,infer_max_tested=256,scenes=2,tokens_per_frame=1024,children=16,
    trained_checkpoint_loaded=False,GPU_execution_verified=False,
    outputs=str(root/'results'),summary=str(root/'SUMMARY.json'))
record['snapshot']=subprocess.check_output(['squeue','-j',job,'-h','-o','%i %P %T %N %b %E'],text=True).strip()
record['polling_stopped']=True
(root/'SUBMITTED.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2),flush=True)
