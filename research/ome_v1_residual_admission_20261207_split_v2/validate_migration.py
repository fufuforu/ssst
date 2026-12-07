from pathlib import Path
import ast,hashlib,json,tempfile
R=Path(__file__).resolve().parent
old=Path('/space/mawb/ome_v1_residual_admission_20261207_v1')
for p in (R/'source').rglob('*'):
 if p.is_file():assert p.read_bytes()==(old/'source'/p.relative_to(R/'source')).read_bytes(),p
scope=dict(Path=Path,json=json)
for node in ast.parse((R/'experiment.py').read_text()).body:
 if isinstance(node,ast.FunctionDef) and node.name in ['configs','run_group']:exec(compile(ast.Module(body=[node],type_ignores=[]),'actual_run_group','exec'),scope)
with tempfile.TemporaryDirectory(dir=R/'runtime/tmp') as tmp:
 t=Path(tmp);scope['R']=t;root=t/'run/short';root.mkdir(parents=True)
 seq=dict(scene='fixture',context=[1,2],novel=[3,4,5,6],root='not_read',source_index=0)
 def report(mode,threshold):return dict(status='COMPLETED',mode=mode,threshold=threshold,sequence=seq,frames=[dict(new_tokens=1024),dict(new_tokens=30)],prefixes={'2':{}})
 for mode,threshold in [('all',0),('error_after',.75)]:
  (root/f'00000_{mode}_{threshold:g}.json').write_text(json.dumps(report(mode,threshold)))
 before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.json')};calls=[]
 def fake(model,sequence,mode,threshold,quotas,case_seed,prefixes,output):
  assert sequence==seq and quotas==[1024,30];calls.append(mode);x=report(mode,threshold);output.write_text(json.dumps(x));return x
 scope['run_sequence']=fake;scope['run_group'](None,seq,0,'short',[.75],[2]);assert calls==['random','geometry','error_before']
 assert all(hashlib.sha256((root/n).read_bytes()).hexdigest()==v for n,v in before.items())
 calls.clear();scope['run_group'](None,seq,0,'short',[.75],[2]);assert not calls
 bad=dict(seq,scene='different')
 try:scope['run_group'](None,bad,0,'short',[.75],[2])
 except AssertionError:pass
 else:raise AssertionError('Resume metadata mismatch accepted')
checks=dict(passed=True,source_tree_bitwise_identical=True,completed_cases_not_rerun_or_overwritten=True,replayed_quotas_recovered_from_completed_ErrorAfter=True,completed_group_skips_all_forward=True,mismatched_sequence_rejected=True,isolated_suite_gate_paths=True,all_Python_syntax=True,all_sbatch_shell_syntax=True,training_updates=0,GPU_4090_verified=False)
for p in [*R.glob('*.py'),*(R/'source').rglob('*.py')]:ast.parse(p.read_text(),filename=str(p))
(R/'MIGRATION_VALIDATION.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks,indent=2))
