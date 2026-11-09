from support import BASE,read,write,sha,verify_run,validate_records
import ast,math
old=BASE.parent/'qpanchor1_instok_Dfresh4096_continue4_eval4_20261106_v1/eval'
a=(old/'scorer.py').read_text();b=(BASE/'scorer.py').read_text()
def normalized(s):
 t=ast.parse(s)
 for node in ast.walk(t):
  if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='provenance' for x in node.targets):node.value=ast.Constant(value='PROVENANCE_PATH_ONLY')
 return ast.dump(t)
assert normalized(a)==normalized(b)
assert "read(Path(__file__).resolve().parent / 'PROTOCOL_AUDIT.json')" in b
cfg=verify_run(BASE/'fresh4');r=read(BASE/'fresh4/SMOKE_EXPORT_COMPLETE.json');pairs=read(BASE/'val_pair_4views.json');audit=read(BASE/'PROTOCOL_AUDIT.json')['records'];assert len(pairs)==len(audit)==1860
validate_records(r['records'],[0,930,1859],pairs)
from pathlib import Path
for row in r['records']:
 scope_counts={'novel_ids':4,'original_target6_ids':6}
 for filename in ['render_scores.json','depth_scores.json']:
  data=read(Path(r['output'])/row['name']/filename);assert len(data)==8
  frames=[int(Path(x['item']).stem.rsplit('_',1)[1]) for x in data];assert set(frames)==set(pairs[row['index']]['target_ids'])
  for key,count in scope_counts.items():assert sum(f in audit[row['index']][key] for f in frames)==count
shards=[list(range(i,1860,4)) for i in range(4)];assert sorted(sum(shards,[]))==list(range(1860))
assert cfg['checkpoint_sha256']==r['checkpoint_sha256'];assert r['parameter_updates']==0 and r['parameter_versions_unchanged'];assert len({p['scan'] for p in pairs})==312
write(BASE/'CPU_PREFLIGHT.json',dict(status='PASSED',source_checkpoint_sha256=cfg['checkpoint_sha256'],source_cumulative_epochs=8,source_cumulative_updates=8344,source_checkpoint_and_dependencies_hashes_verified=True,score_math_AST_unchanged=True,protocol_lookup_resolved=True,smoke_saved_scores_novel4_and_target6_counts_verified=True,windows=1860,scenes=312,four_shards_exact_coverage=True,gpu_rescoring_verified=False))
print('CPU_PREFLIGHT_PASSED',flush=True)
