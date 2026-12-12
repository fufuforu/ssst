"""Admit unchanged production code using old full gates + new branch coverage."""
import json,hashlib,math,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=Path('/space/mawb/persistent_object_joint_1epoch_20261212_v1')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    runpy.run_path(str(ROOT/'verify_snapshot.py'),run_name='__main__')
    # Old results remain tied to their actual sealed source, not re-labelled as
    # results from a rerun. Any production change requires fresh full GPU gates.
    old=read(BASE/'CODE_SNAPSHOT.json');oldseal=sha(BASE/'CODE_SNAPSHOT.json')
    for name,digest in old['files'].items():assert sha(BASE/name)==digest,name+' old sealed source changed'
    production=[]
    for name,digest in old['files'].items():
        if name.endswith('.py') and not name.startswith('tests/') and name not in ('verify_gates.py','verify_snapshot.py','validate_renderer_gpu.py'):
            assert sha(BASE/name)==digest,name+' old evidence changed'
            assert sha(ROOT/name)==digest,name+' production changed; full gate rerun required'
            production.append(name)
    hashes=set();counts={};coverage={}
    for arm in ('A','B','C'):
        run=BASE/'gates'/arm;gate=read(run/'COMPLETE.json')
        assert gate['status']=='PASS' and gate['world']==8 and gate['updates']==3 and gate['source_seal_sha256']==oldseal
        assert read(BASE/f'RENDERER_{arm}.json')['passed']
        natural=0
        for rank in range(8):
            init=read(run/f'INITIAL_rank{rank}.json');hashes.add(init['core_sha256']);counts.setdefault(arm,set()).add(init['trainable_parameters'])
            assert init['full_task_training'] and not init['task_checkpoint_loaded'] and not init['B0c_loaded'] and init['teacher_frozen'] and init['zero_residual']
            for name in ('UPDATES','RESTORE','INFERENCE'):assert read(run/f'{name}_rank{rank}.json')['status']=='PASS'
            for step in (1,2,3):assert read(run/f'GPU_STEP_{step}_rank{rank}.json')['status']=='PASS'
            inf=read(run/f'INFERENCE_rank{rank}.json');natural+=inf['persistent_observed_rows']
            assert inf['causal16'] and inf['no_GT_in_formal_forward'] and inf['duplicate_ID_commits']==0
            if arm!='A':
                assert inf['persistent_rows_exercised']>0
                fixture=read(ROOT/'contracts'/arm/f'rank{rank}.json')
                assert fixture['status']=='PASS' and fixture['controlled_fixture'] and fixture['world']==8 and fixture['rank']==rank
                assert fixture['object_dim']==2048 and fixture['object_layers']==4 and fixture['observations_aggregated']==2
                for flag in ('EXIST_history_updated','NEW_preserves_unobserved_state','invalid_observations_preserve_state','unique_ID_commit','unpatched_Explicit_ID_loss','parameter_values_unchanged','GT_used_only_in_loss','production_routing_unchanged'):assert fixture[flag],flag
                assert fixture['historical_readout_gradient']>0 and all(math.isfinite(v) and v>0 for v in fixture['gradient_L1'].values())
                assert set(fixture['gradient_L1'])==({'classification','membership','explicit_id','updater'} if arm=='C' else {'classification','membership','explicit_id'})
        assert (BASE/'evaluation'/f'{arm}_step003_gate_stageA.json').exists()
        coverage[arm]=dict(natural_history_associations=natural,controlled_update_contract_ranks=8 if arm!='A' else 0)
    assert len(hashes)==1 and all(len(v)==1 for v in counts.values())
    counts={k:next(iter(v)) for k,v in counts.items()};assert counts['A']==counts['B'] and counts['C']-counts['B']==2506753
    for rank in range(8):
        b=read(ROOT/'contracts/B'/f'rank{rank}.json');c=read(ROOT/'contracts/C'/f'rank{rank}.json')
        assert math.isclose(b['observed_output_checksum'],c['observed_output_checksum'],rel_tol=1e-6,abs_tol=1e-5),'B/C initial controlled q_base mismatch'
    report=dict(status='PASS',source_seal_sha256=sha(ROOT/'CODE_SNAPSHOT.json'),shared_core_sha256=next(iter(hashes)),trainable_parameters=counts,
        world=8,epochs=1,updates=1043,teacher_frozen=True,all_task_branches_trainable=True,prior_full_gate_root=str(BASE),prior_full_gate_source_seal=oldseal,
        unchanged_production_files=len(production),branch_coverage=coverage,
        caveat='Controlled fixtures prove engineering branch coverage, not learned association quality. Fresh natural association count is retained as zero, not relabelled as success.')
    tmp=ROOT/'ALL_GATES_PASSED.tmp';tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(ROOT/'ALL_GATES_PASSED.json');print(json.dumps(report))
if __name__=='__main__':main()
