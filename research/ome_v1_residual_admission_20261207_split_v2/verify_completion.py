from pathlib import Path
import json
R=Path(__file__).resolve().parent
for suite,world in [('long',4),('short',8)]:
 for rank in range(world):
  base=R/'run/gates'/suite
  for stage in ['GATE','EXPERIMENT']:
   x=json.loads((base/f'{stage}_COMPLETE_rank{rank}.json').read_text());assert x['passed'] and x['suite']==suite and x['world']==world
  gate=json.loads((base/f'GPU_GATE_rank{rank}.json').read_text());assert gate['passed']
  assert ('4090' if suite=='short' else 'A6000') in gate['GPU']
print('Both suites and hardware-specific GPU gates completed')
