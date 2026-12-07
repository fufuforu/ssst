import ast,json,hashlib,os
from pathlib import Path
from ria_common import ROOT,BASE,digest,write
checkpoint=BASE/'run/checkpoints/step_004172/model.pt'
assert digest(checkpoint)=='3c14205e702b505b73db0ea6348ed6ab9db0090fe333581dc61ebd1d9574a062'
pin=json.loads((ROOT/'OFFICIAL_WEIGHTS.json').read_text());assert digest(pin['path'])==pin['sha256']
protocol=json.loads((ROOT/'DATA_PROTOCOL.json').read_text());assert digest(protocol['manifest'])==protocol['sha256']
pair=Path('/space/mawb/streamvggt_2view_a2causal_siu3r1860_eval_20261204_v1/protocol/val_pair.json')
assert digest(pair)=='0f130b5e958e377b3e8c9ce3dd2b0afec738b513ab210f8b62da16ed00eb01a7'
data=json.loads(Path(protocol['manifest']).read_text());counts={k:sum(r['split']==k for r in data['records']) for k in ['train','val']};assert counts==dict(train=8337,val=1625)
assert len(json.loads(pair.read_text()))==1860
critical=['model.py','explicit_identity.py','explicit_runtime.py','objects.py','reconstruction.py','gaussian_geometry.py','ome.py','evaluation_cameras.py','rendering.py','config.py']
parity={k:digest(BASE/'source/streamid'/k)==digest(BASE/'evaluation/source/streamid'/k) for k in critical}
assert all(parity.values()),parity
for p in ROOT.rglob('*.py'):
    if 'publication' not in p.parts and 'reference' not in p.parts:ast.parse(p.read_text(encoding='utf-8-sig'))
write(ROOT/'validation/ASSET_VALIDATION.json',dict(passed=True,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),teacher_sha256=pin['sha256'],train_eval_source_parity=parity,data_counts=counts,pair_sha256=digest(pair),all_writes_under=str(ROOT)))
print('ASSET_VALIDATION PASSED',flush=True)
