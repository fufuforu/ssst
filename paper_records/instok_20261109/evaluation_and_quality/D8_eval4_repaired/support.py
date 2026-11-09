import hashlib
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp.'+str(os.getpid()))
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def resolve_eval_config(armroot):
    armroot=Path(armroot)
    cfg=read(armroot/'EVAL_CONFIG.json')
    binding=read(cfg['checkpoint_binding'])
    assert binding['status']=='PASSED'
    assert binding['checkpoint']==cfg['checkpoint']
    assert binding['training_config_sha256']==sha(armroot/'training_configuration.json')
    assert binding['cumulative_epochs']==8 and binding['cumulative_updates']==8344
    assert binding['context_views']==4 and binding['token_count']==4096
    cfg['checkpoint_sha256']=binding['checkpoint_sha256']
    return cfg


def verify_run(armroot):
    armroot=Path(armroot)
    pins=read(BASE/'PINS.json')
    for name,expected in pins['files'].items():assert sha(BASE/name)==expected,name
    for name,expected in pins['external'].items():assert sha(name)==expected,name
    cfg=resolve_eval_config(armroot)
    assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    return cfg


def validate_records(records, expected, pairs):
    indices = [r['index'] for r in records]
    assert len(indices) == len(set(indices)) and set(indices) == set(expected)
    assert len({r['name'] for r in records}) == len(records)
    for row in records:
        pair = pairs[row['index']]
        assert row['name'] == pair['scan']+'_context'+'_'.join(map(str,pair['context_ids']))
        assert row['context_ids'] == pair['context_ids']
        assert row['target_ids'] == pair['target_ids']
        assert row['novel_ids'] == [v for v in pair['target_ids'] if v not in pair['context_ids']]


def validate_window(folder, pair):
    from PIL import Image
    folder = Path(folder)
    for sub, frames in [('rgb',pair['target_ids']),('rgb_gt',pair['target_ids']),
        ('depth',pair['target_ids']),('depth_gt',pair['target_ids']),
        ('context_seg_pred',pair['context_ids']),('context_seg_gt',pair['context_ids']),
        ('target_seg_pred',pair['target_ids']),('target_seg_gt',pair['target_ids'])]:
        infix = '_pred' if sub.endswith('seg_pred') else '_gt' if sub.endswith('seg_gt') else '_'
        expected = {pair['scan']+infix+str(frame)+'.png' for frame in frames}
        assert {p.name for p in (folder/sub).glob('*.png')} == expected, (folder,sub)
        for name in expected:
            with Image.open(folder/sub/name) as image:
                assert image.size == (256,256)
                image.verify()
    for frame in pair['context_ids']:
        name = pair['scan']+'_pred'+str(frame)+'.png'
        assert sha(folder/'context_seg_pred'/name) == sha(folder/'target_seg_pred'/name)


def align_gt(folder, reference, pair):
    """Check real GT identity, allowing only round-vs-truncate depth PNG quantization.

    Canonical score GT is copied from the already completed SIU3R custom4view
    export. This affects scoring files only; generation/render inputs are intact.
    """
    import numpy as np
    import shutil
    from PIL import Image
    depth_max_error_mm=0
    files=[]
    segment_maps={}
    for sub in ['rgb_gt','depth_gt','context_seg_gt','target_seg_gt']:
        for file in (Path(folder)/sub).glob('*.png'):
            canonical=Path(reference)/sub/file.name
            with Image.open(file) as a, Image.open(canonical) as b:
                x,y=np.asarray(a),np.asarray(b)
                assert x.shape==y.shape
                if sub=='depth_gt':
                    error=int(np.abs(x.astype(np.int64)-y.astype(np.int64)).max())
                    assert error<=1,(pair['scan'],sub,file.name,error)
                    depth_max_error_mm=max(depth_max_error_mm,error)
                elif sub.endswith('seg_gt'):
                    def packed(value):
                        v=value.astype(np.int64)
                        return v[:,:,0]+256*v[:,:,1]+65536*v[:,:,2]
                    xp,yp=packed(x),packed(y)
                    assert np.array_equal(xp//1000,yp//1000),(pair['scan'],sub,file.name,'semantic mismatch')
                    forward,reverse=segment_maps.setdefault(sub,({},{}))
                    things=(xp//1000>=3)&(xp//1000<=20)
                    combinations=np.unique(xp[things]*30000+yp[things])
                    for code in combinations.tolist():
                        a,b=divmod(code,30000)
                        assert forward.setdefault(a,b)==b,(sub,'instance split',a,b)
                        assert reverse.setdefault(b,a)==a,(sub,'instance merge',a,b)
                else:
                    assert np.array_equal(x,y),(pair['scan'],sub,file.name)
            files.append((file,canonical))
    for file,canonical in files:
        shutil.copy2(canonical,file)
        assert sha(file)==sha(canonical)
    return dict(status='PASSED',depth_quantization_max_error_mm=depth_max_error_mm,
                panoptic_semantics_equal=True,thing_instance_partition_bijective=True,
                canonical_gt='completed SIU3R custom4view export',files=len(files))

