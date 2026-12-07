"""Prepare independent experiment; immutable sources are read, never modified."""
from pathlib import Path
import shutil,json,hashlib
R=Path('/space/mawb/ria_20261207_v1');B=Path('/space/mawb/streamvggt_novelcamgrad_multidistill_20261206_v1')
assert str(R.resolve()).startswith('/space/mawb/')
assert not (R/'source').exists()
shutil.copytree(B/'source',R/'source',ignore=shutil.ignore_patterns('__pycache__'))
for name in ['runtime.py','DATA_PROTOCOL.json','OFFICIAL_WEIGHTS.json']:
    shutil.copy2(B/name,R/name)
for name in ['logs','run','checkpoints','validation','publication','evaluation','runtime/cache','runtime/tmp','reference/previous']:(R/name).mkdir(parents=True,exist_ok=True)
for name in ['data_adapter.py','evaluate.py','rgb_metrics.py','selected_metrics.py']:
    shutil.copy2(B/'evaluation'/name,R/'evaluation'/name)
shutil.copy2(B/'evaluation/run/COMPLETE.json',R/'reference/BASELINE_89567.json')
for root,files in [
 ('geometry_aware_explicitid_stage1_20261205_v1',['README.md','HANDOFF.md','run/REVIEWED_RESULTS.md','run/REVIEW_VERIFICATION.json']),
 ('explicitid_gate_diagnosis_20261205_v1',['DIAGNOSIS.json']),
 ('explicitid_conflict_GT_diagnostic_20261205_v1',['RESULTS.json']),
 ('streamvggt_novelcamgrad_multidistill_20261206_v1',['EXPERIMENT.json','run/COMPLETE.json','evaluation/CONFIG.json'])]:
    for f in files:
        p=Path('/space/mawb')/root/f;out=R/'reference/previous'/root/f;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,out)
p=R/'source/streamid/model.py';s=p.read_text()
s=s.replace("output=self.identity.runtime(features[0,things],self.memory)","""current=None
            if hasattr(self.identity,'runtime_scene') or getattr(self,'ria_observer',None):
                current=record_from_frame(result,0,membership.new_zeros(c.tokens_per_frame*c.children,c.id_slots+2),c.children,c.ome_median_iterations)
            if hasattr(self.identity,'runtime_scene'):
                output=self.identity.runtime_scene(features[0,things],self.memory,current,self.scene_records,result['token_membership'][0,0,:,things],self.ome)
            else:output=self.identity.runtime(features[0,things],self.memory)
            if getattr(self,'ria_observer',None):
                self.ria_observer(self,features[0,things],current,self.scene_records,result['token_membership'][0,0,:,things],things,output)
            self.ria_last_output=output""")
p.write_text(s)
manifest={str(p.relative_to(B/'source')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (B/'source').rglob('*') if p.is_file() and '__pycache__' not in p.parts}
(R/'BASE_SOURCE.json').write_text(json.dumps(manifest,indent=2))
print('PREPARED',R)
