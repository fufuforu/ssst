"""Exact SIU3R official pair list, input-only RGB observations, no sample replacement."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from PIL import Image
ROOT=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/streamvggt_2view_a2causal_siu3r1860_eval_20261204_v1')


def read_sample(index):
    pair=(ROOT/'protocol/val_pair.json').read_bytes()
    if hashlib.sha256(pair).hexdigest()!='0f130b5e958e377b3e8c9ce3dd2b0afec738b513ab210f8b62da16ed00eb01a7':raise ValueError('Frozen SIU3R pair list changed')
    rows=json.loads(pair);r=rows[index]
    scene=ROOT/'dataset_snapshot/val'/r['scan'];audit=json.loads((ROOT/'data_audit'/f"{r['scan']}.json").read_text())
    names=['intrinsic.txt']+[f'{d}/{f}.{suffix}' for f in r['target_ids'] for d,suffix in [('color','jpg'),('panoptic','png'),('extrinsic','txt')]]
    for name in names:
        st=(scene/name).stat();a=audit['files'][name]
        if st.st_size!=a['size'] or st.st_mtime_ns!=a['mtime_ns']:raise ValueError('Frozen input changed '+str(scene/name))
    rgb=[];sem=[];ins=[];poses=[]
    for frame in r['target_ids']:
        with Image.open(scene/'color'/f'{frame}.jpg') as im:a=np.asarray(im.convert('RGB')).copy()
        assert a.shape==(256,256,3)
        rgb.append(torch.from_numpy(a).permute(2,0,1).float()/255.)
        with Image.open(scene/'panoptic'/f'{frame}.png') as im:a=np.asarray(im).astype(np.int64)
        packed=a[...,0]+256*a[...,1]+65536*a[...,2];sem.append(packed//1000);ins.append(packed%1000)
        poses.append(torch.from_numpy(np.loadtxt(scene/'extrinsic'/f'{frame}.txt').astype(np.float32)))
    poses=torch.stack(poses);ctx=[r['target_ids'].index(f) for f in r['context_ids']]
    assert len(ctx)==2 and r['context_ids']==sorted(r['context_ids'])
    # Preserve the training loader gauge and the native context-only camera fit.
    poses=torch.linalg.inv(poses[ctx[0]])[None]@poses;poses=poses.clone();poses[:,:3,3]*=.15
    k=torch.from_numpy(np.loadtxt(scene/'intrinsic.txt').astype(np.float32)[:3,:3])
    return dict(row=r,RGB=torch.stack(rgb),GT_sem=np.stack(sem),GT_ins=np.stack(ins),GT_c2w=poses,GT_K=k,context_positions=ctx,
        novel_positions=[j for j in range(6) if j not in ctx])
