import json
from common import ROOT,VARIANTS,write
assert json.loads((ROOT/'validation/CPU_VALIDATION.json').read_text())['passed']
for rank in range(8):
    assert json.loads((ROOT/f'validation/RUNTIME_rank{rank}.json').read_text())['passed']
    for v in VARIANTS:assert json.loads((ROOT/f'validation/{v}_TRAIN_rank{rank}.json').read_text())['passed']
write(ROOT/'validation/GPU_GATE_COMPLETE.json',dict(passed=True,world=8,variants=VARIANTS,all_original_frozen_except_shared_objects_scope=True,identity_frozen=True,causal_RGB_only=True,original_renderer=True))
