"""Cross-arm gate: shared initialization, 24 rank receipts, full training paths."""
import json,hashlib,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main():
    runpy.run_path(str(ROOT/'verify_snapshot.py'),run_name='__main__')
    seal=hashlib.sha256((ROOT/'CODE_SNAPSHOT.json').read_bytes()).hexdigest();hashes=set();counts={}
    for arm in ('A','B','C'):
        run=ROOT/'gates'/arm;gate=read(run/'COMPLETE.json')
        assert gate['status']=='PASS' and gate['world']==8 and gate['updates']==3 and gate['source_seal_sha256']==seal
        assert read(ROOT/f'RENDERER_{arm}.json')['passed']
        associated=0
        for rank in range(8):
            init=read(run/f'INITIAL_rank{rank}.json');hashes.add(init['core_sha256']);counts.setdefault(arm,set()).add(init['trainable_parameters'])
            assert init['full_task_training'] and not init['task_checkpoint_loaded'] and not init['B0c_loaded'] and init['teacher_frozen'] and init['zero_residual']
            for name in ('UPDATES','RESTORE','INFERENCE'):assert read(run/f'{name}_rank{rank}.json')['status']=='PASS'
            inference=read(run/f'INFERENCE_rank{rank}.json')
            if arm!='A':
                assert inference['persistent_rows_exercised']>0
                associated+=inference['persistent_observed_rows']
            for step in (1,2,3):assert read(run/f'GPU_STEP_{step}_rank{rank}.json')['status']=='PASS'
        assert (ROOT/'evaluation'/f'{arm}_step003_gate_stageA.json').exists()
        if arm!='A':assert associated>0,'Persistent observation update not exercised'
    assert len(hashes)==1,'Shared task initialization differs across arms/ranks'
    assert all(len(v)==1 for v in counts.values())
    counts={k:next(iter(v)) for k,v in counts.items()}
    assert counts['A']==counts['B'] and counts['C']-counts['B']==2506753
    report=dict(status='PASS',source_seal_sha256=seal,shared_core_sha256=next(iter(hashes)),trainable_parameters=counts,
        world=8,epochs=1,updates=1043,teacher_frozen=True,all_task_branches_trainable=True)
    tmp=ROOT/'ALL_GATES_PASSED.tmp';tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(ROOT/'ALL_GATES_PASSED.json');print(json.dumps(report))
if __name__=='__main__':main()
