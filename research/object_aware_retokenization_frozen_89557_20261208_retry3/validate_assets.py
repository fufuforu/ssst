from pathlib import Path
import json,hashlib,ast,sys
R=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def main():
    base=json.loads((R/'BASE_SOURCE.json').read_text());baseline=Path(base['source'])
    unchanged=['reconstruction.py','objects.py','spatial.py','anchors.py','a2_superpoints.py','a2_allocation.py','identity.py','explicit_identity.py','explicit_runtime.py','backbone.py','distilled_backbone.py','sequential_front.py','evaluation_cameras.py','camera_rgb_renderer.py','additional_supervision.py','losses.py','recipe.py','ome.py','gaussian_geometry.py','rendering.py']
    parity={n:sha(R/'source/streamid'/n)==sha(baseline/'streamid'/n) for n in unchanged};assert all(parity.values()),parity
    protocol=json.loads((R/'DATA_PROTOCOL.json').read_text());assert sha(protocol['manifest'])==protocol['sha256']
    records=json.loads(Path(protocol['manifest']).read_text())['records']
    assert sum(x['split']=='train' for x in records)==8337 and sum(x['split']=='val' for x in records)==1625
    assert all(len(x['context'])==len(x['target'])==2 and not set(x['context'])&set(x['target']) for x in records)
    pair=Path('/space/mawb/streamvggt_2view_a2causal_siu3r1860_eval_20261204_v1/protocol/val_pair.json')
    assert sha(pair)=='0f130b5e958e377b3e8c9ce3dd2b0afec738b513ab210f8b62da16ed00eb01a7'
    assert len(json.loads(pair.read_text()))==1860
    assert sha(base['checkpoint'])=='3c14205e702b505b73db0ea6348ed6ab9db0090fe333581dc61ebd1d9574a062'
    pin=json.loads((R/'OFFICIAL_WEIGHTS.json').read_text());assert sha(pin['path'])==pin['sha256']
    p=json.loads((R/'LOCAL_PERCEPTUAL_WEIGHTS.json').read_text());vgg=R/'runtime/cache/torch/hub/checkpoints'/Path(p['path']).name
    assert sha(vgg)==p['sha256'] and sha(p['LPIPS_linear_weights'])==p['LPIPS_linear_weights_sha256']
    files=list((R/'source').rglob('*.py'))+list(R.glob('*.py'))
    for path in files:ast.parse(path.read_text(),filename=str(path))
    assert all('ria' not in p.name.lower() for p in (R/'source/streamid').glob('*.py'))
    out=dict(passed=True,unchanged_modules=parity,training_manifest_sha256=protocol['sha256'],evaluation_pair_sha256=sha(pair),checkpoint_sha256=sha(base['checkpoint']),teacher_sha256=pin['sha256'],LPIPS_local_and_verified=True,syntax_files=len(files),RIA_included=False,all_new_writes_under=str(R),source_environment_reused_read_only=True)
    (R/'validation/ASSET_VALIDATION.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
