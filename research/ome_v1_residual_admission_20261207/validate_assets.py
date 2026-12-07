"""Verify audited RGB/labels and pinned weights; no extraction or GT geometry."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent
ROOT=Path('/space/mawb/streamvggt_2view_a2causal_siu3r1860_eval_20261204_v1')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(16*1024**2),b''):h.update(b)
    return h.hexdigest()
pairs=json.loads((ROOT/'protocol/val_pair.json').read_text());assert len(pairs)==1860
assert sha(ROOT/'protocol/val_pair.json')=='0f130b5e958e377b3e8c9ce3dd2b0afec738b513ab210f8b62da16ed00eb01a7'
streams=json.loads((R/'STREAMS.json').read_text())['streams'];assert len(streams)==12
assert len({s['scene'].rsplit('_',1)[0] for s in streams})==12
required={}
for p in pairs:required.setdefault(p['scan'],set()).update(p['target_ids'])
for p in streams:
    assert len(p['context'])==32 and len(p['novel'])==4 and not set(p['context'])&set(p['novel'])
    assert p['context']==sorted(p['context'])
    required.setdefault(p['scene'],set()).update(p['context']+p['novel'])
files=0;size=0
for scene,frames in required.items():
    audit=json.loads((ROOT/'data_audit'/f'{scene}.json').read_text())
    for frame in frames:
        for folder,suffix in [('color','jpg'),('panoptic','png')]:
            name=f'{folder}/{frame}.{suffix}';expected=audit['files'][name];p=ROOT/'dataset_snapshot/val'/scene/name
            assert p.stat().st_size==expected['size'] and sha(p)==expected['sha256'],str(p)
            files+=1;size+=p.stat().st_size
base=json.loads((R/'BASE_SOURCE.json').read_text());checkpoint=Path(base['checkpoint']);ckhash=sha(checkpoint)
teacher=json.loads((R/'OFFICIAL_WEIGHTS.json').read_text());assert sha(teacher['path'])==teacher['sha256']
report=dict(passed=True,RGB_and_label_files_verified=files,bytes_verified=size,checkpoint=str(checkpoint),checkpoint_sha256=ckhash,teacher_sha256=teacher['sha256'],long_streams=12,short_windows=1860,GT_geometry_files_read=0,training_updates=0)
(R/'ASSET_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
