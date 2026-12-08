from pathlib import Path
import os,json,hashlib,shutil,ast
R=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1');B=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/streamvggt_novelcamgrad_multidistill_20261206_v1')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
assert sha(B/'run/checkpoints/step_004172/model.pt')=='3c14205e702b505b73db0ea6348ed6ab9db0090fe333581dc61ebd1d9574a062'
pin=json.loads((R/'OFFICIAL_WEIGHTS.json').read_text());assert sha(pin['path'])==pin['sha256']
b0c=json.loads((R/'reference/RIA_TRAIN_COMPLETE.json').read_text());assert sha(R/'reference/B0c.pt')==b0c['checkpoints']['B0c']
protocol=json.loads((R/'DATA_PROTOCOL.json').read_text());assert sha(protocol['manifest'])==protocol['sha256']
pair=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/streamvggt_2view_a2causal_siu3r1860_eval_20261204_v1/protocol/val_pair.json')
assert sha(pair)=='0f130b5e958e377b3e8c9ce3dd2b0afec738b513ab210f8b62da16ed00eb01a7'
assert len(json.loads(pair.read_text()))==1860
weights=json.loads((B/'LOCAL_PERCEPTUAL_WEIGHTS.json').read_text());src=Path(weights['path']);assert sha(src)==weights['sha256']
dest=R/'runtime/cache/torch/hub/checkpoints'/src.name;dest.parent.mkdir(parents=True,exist_ok=True)
if not dest.exists():
    try:os.link(src,dest)
    except OSError:shutil.copy2(src,dest)
assert sha(dest)==weights['sha256']
weights['path']=str(dest)
assert sha(weights['LPIPS_linear_weights'])==weights['LPIPS_linear_weights_sha256']
(R/'LOCAL_PERCEPTUAL_WEIGHTS.json').write_text(json.dumps(weights,indent=2))
syntax=[]
for p in R.rglob('*.py'):
    if 'reference' not in p.parts and 'publication' not in p.parts:ast.parse(p.read_text(encoding='utf-8-sig'));syntax.append(str(p.relative_to(R)))
receipt=dict(passed=True,base_checkpoint_sha256=sha(B/'run/checkpoints/step_004172/model.pt'),B0c_sha256=sha(R/'reference/B0c.pt'),teacher_sha256=pin['sha256'],pair_sha256=sha(pair),manifest_sha256=protocol['sha256'],LPIPS_vgg_sha256=weights['sha256'],LPIPS_linear_sha256=weights['LPIPS_linear_weights_sha256'],LPIPS_cache_hardlinked=os.stat(src).st_ino==os.stat(dest).st_ino,python_syntax_files=len(syntax),writes_within=str(R))
(R/'validation/ASSETS.json').write_text(json.dumps(receipt,indent=2))
print('ASSETS PASSED',json.dumps(receipt))
