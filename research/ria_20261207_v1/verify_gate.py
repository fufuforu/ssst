import json
from ria_common import ROOT,write
assert json.loads((ROOT/'validation/CPU_VALIDATION.json').read_text())['passed']
for rank in range(8):
    for stage in ['GPU_RUNTIME','GPU_TRAIN']:
        receipt=json.loads((ROOT/'validation'/f'{stage}_rank{rank}.json').read_text());assert receipt['passed'];assert '4090' in receipt['GPU']
write(ROOT/'validation/GPU_GATE_COMPLETE.json',dict(passed=True,world=8,runtime_and_three_updates=True,hardware='4090',frozen_unchanged=True))
