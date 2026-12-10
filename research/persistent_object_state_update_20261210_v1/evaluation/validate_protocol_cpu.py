from pathlib import Path
import sys,json,hashlib
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R),str(R/'source')]
from data_adapter import read_sample,ROOT
T=Path(json.loads((R/'CONFIG.json').read_text())['training_root'])
pins=json.loads((R/'PROTOCOL_INPUTS.json').read_text())['metric_code_sha256']
for name,digest in pins.items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest
rows=json.loads((ROOT/'protocol/val_pair.json').read_text());assert len(rows)==1860
for r in rows:
 assert len(r['context_ids'])==2 and len(r['target_ids'])==6 and set(r['context_ids']).issubset(r['target_ids'])
sample=read_sample(0);assert sample['RGB'].shape==(6,3,256,256)
assert len(sample['context_positions'])==2 and len(sample['novel_positions'])==4
for p in (T/'source').rglob('*'):
 if p.is_file() and '__pycache__' not in p.parts:assert p.read_bytes()==(R/'source'/p.relative_to(T/'source')).read_bytes(),str(p)
report=dict(passed=True,windows=1860,original_v4_metric_code_byte_identical=True,frozen_first_sample_asset_audit_passed=True,training_evaluation_model_sources_identical=True,camera_protocol='anysplat_style_existing_causal_student',uses_target_RGB_for_camera=True,GPU_verified=False)
(R/'CPU_PROTOCOL_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
