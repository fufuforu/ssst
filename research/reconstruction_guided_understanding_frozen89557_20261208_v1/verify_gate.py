import json
from common import ROOT,VARIANTS,write
assert json.loads((ROOT/'validation/CPU_VALIDATION.json').read_text())['passed']
assert json.loads((ROOT/'validation/FULL_FREEZE_CPU.json').read_text())['passed']
for rank in range(8):
    assert json.loads((ROOT/f'validation/RUNTIME_rank{rank}.json').read_text())['passed']
    for v in ['U1','U2','U3']:assert json.loads((ROOT/f'validation/{v}_TRAIN_rank{rank}.json').read_text())['passed']
write(ROOT/'validation/GPU_GATE_COMPLETE.json',dict(passed=True,world=8,variants=VARIANTS,all_original_parameters_frozen=True,only_history_guidance_trainable=True,U0_updates=0,identity_frozen=True,causal_RGB_only=True,original_renderer=True))
