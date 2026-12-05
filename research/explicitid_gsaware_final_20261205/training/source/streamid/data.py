"""Frozen 4-context / 4-disjoint-target manifests; GT stays supervision-side."""
import hashlib
import json
import os
import tarfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image

SNAPSHOT=Path('/space/blocks/mawb_qpanchor1_verified_data_20261028_v1/manifest.json')
SNAPSHOT_SHA='012e2846cec7d440bbad291ad5d0a4049306598b140d0a2d711eb8665c1e37f2'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda:f.read(8*1024**2),b''):h.update(x)
    return h.hexdigest()


def prepare_manifest(output):
    output=Path(output)
    if output.exists():raise ValueError('Do not overwrite sampling protocol')
    assert sha(SNAPSHOT)==SNAPSHOT_SHA
    snapshot=json.loads(SNAPSHOT.read_text());records=[];excluded=[]
    for pack in snapshot['packs']:
        path=SNAPSHOT.parent/pack['path']
        with tarfile.open(path,'r:') as tar:index=json.load(tar.extractfile('__index__.json'))
        frames=sorted(int(Path(row['path']).stem) for row in index['files'] if '/color/' in row['path'])
        # Same physical scene may be recorded under several scans; preserve the
        # original train/val split and never mix targets into encoder inputs.
        if len(frames)<8:excluded.append(dict(scene=pack['scene'],reason='fewer_than_8_RGB_frames'));continue
        # Contiguous groups in sorted available sparse frames. Four interleaved
        # Context observations, four fixed independent Target observations.
        starts=list(range(0,len(frames)-7,8))
        for start in starts:
            selected=frames[start:start+8]
            # Verified packs contain sparse samples from several distant old
            # windows. Sorted adjacency alone can jump hundreds of frames.
            if max(b-a for a,b in zip(selected,selected[1:]))>100 or selected[-1]-selected[0]>200:
                excluded.append(dict(scene=pack['scene'],window_start=start,reason='temporal_gap_over100_or_span_over200'))
                continue
            context=selected[::2];target=selected[1::2]
            if set(context)&set(target):raise ValueError('Context/Target overlap')
            records.append(dict(scene=pack['scene'],split=pack['split'],context=context,target=target,
                pack=str(path),pack_sha256=pack['sha256'],window_start=start))
    result=dict(schema=1,snapshot_sha256=SNAPSHOT_SHA,records=records,excluded=excluded,
        sampling='8 consecutive available sparse frame IDs, even positions Context4, odd Target4; context sorted',
        overlap_policy='max adjacent frame gap100 and total8-frame span200; prediction-independent; actual IoU not filtered',
        train_samples=sum(x['split']=='train' for x in records),val_samples=sum(x['split']=='val' for x in records),
        train_scenes=sorted({x['scene'] for x in records if x['split']=='train'}),
        val_scenes=sorted({x['scene'] for x in records if x['split']=='val'}))
    if set(result['train_scenes'])&set(result['val_scenes']):raise ValueError('Scene split leakage')
    output.write_text(json.dumps(result,indent=2)+'\n');return result


def stage_pack(record,cache):
    """Verify every byte once, keep hash-keyed read-only scene extraction."""
    import fcntl
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    root=cache/record['pack_sha256'];ready=root/'READY.json'
    with (cache/(record['pack_sha256']+'.lock')).open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if ready.exists():return root/record['split']/record['scene']
        if sha(record['pack'])!=record['pack_sha256']:raise ValueError('Dataset pack SHA differs')
        root.mkdir(exist_ok=True)
        with tarfile.open(record['pack'],'r:') as tar:
            index=json.load(tar.extractfile('__index__.json'));expected={r['path']:r for r in index['files']}
            for member in tar:
                if member.name=='__index__.json':continue
                if member.name not in expected or not member.isfile():raise ValueError('Unexpected pack member')
                path=(root/member.name).resolve()
                if os.path.commonpath((str(path),str(root.resolve())))!=str(root.resolve()):raise ValueError('Unsafe member')
                row=expected[member.name];blob=tar.extractfile(member).read()
                if len(blob)!=row['size'] or hashlib.sha256(blob).hexdigest()!=row['sha256']:raise ValueError('Corrupt pack member')
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(blob)
        ready.write_text(json.dumps(dict(pack_sha256=record['pack_sha256'],files=len(expected))))
    return root/record['split']/record['scene']


def read_rgb(scene,frames):
    result=[]
    for frame in frames:
        with Image.open(scene/'color'/f'{frame}.jpg') as im:rgb=np.asarray(im.convert('RGB')).copy()
        if rgb.shape!=(256,256,3):raise ValueError('Expected unchanged processed256')
        result.append(torch.from_numpy(rgb).permute(2,0,1).float()/255)
    return torch.stack(result)


def read_labels(scene,frames):
    semantic=[];instance=[];depth=[]
    for frame in frames:
        with Image.open(scene/'panoptic'/f'{frame}.png') as im:packed=np.asarray(im).astype(np.int64)
        if packed.ndim==3:packed=packed[...,0]+256*packed[...,1]+65536*packed[...,2]
        sem=packed//1000-1;sem[(sem<0)|(sem>19)]=255
        semantic.append(torch.from_numpy(sem));instance.append(torch.from_numpy(packed%1000))
        with Image.open(scene/'depth'/f'{frame}.png') as im:dep=np.asarray(im).astype(np.float32)/1000
        depth.append(torch.from_numpy(dep)[None])
    return torch.stack(semantic),torch.stack(instance),torch.stack(depth)


class SequenceDataset(torch.utils.data.Dataset):
    def __init__(self,manifest,split,cache):
        value=json.loads(Path(manifest).read_text());self.records=[r for r in value['records'] if r['split']==split]
        self.cache=Path(cache)
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        record=self.records[index]
        if 'scene_root' in record:
            scene=Path(record['scene_root'])
            audit=json.loads(Path(record['data_audit']).read_text())
            if str(scene)!=audit['root']:raise ValueError('Audit scene mismatch')
            for frame in record['context']+record['target']:
                for folder,suffix in [('color','jpg'),('depth','png'),('panoptic','png'),('extrinsic','txt')]:
                    relative=f'{folder}/{frame}.{suffix}';expected=audit['files'][relative];stat=(scene/relative).stat()
                    if stat.st_size!=expected['size'] or stat.st_mtime_ns!=expected['mtime_ns']:raise ValueError('Audited frame changed: '+relative)
            expected=audit['files']['intrinsic.txt'];stat=(scene/'intrinsic.txt').stat()
            if stat.st_size!=expected['size'] or stat.st_mtime_ns!=expected['mtime_ns']:raise ValueError('Audited intrinsics changed')
        else:scene=stage_pack(record,self.cache)
        context=record['context'];targets=record['target'];frames=context+targets
        if len(context)!=2 or len(targets)!=2 or set(context)&set(targets):raise ValueError('2+2 training protocol')
        if context!=sorted(context) or len(set(context))!=2 or len(set(targets))!=2:
            raise ValueError('Context must be four unique ordered frame IDs; Targets must be unique')
        k=np.loadtxt(scene/'intrinsic.txt').astype(np.float32)
        intr=torch.tensor([k[0,0],k[1,1],k[0,2],k[1,2]]).repeat(len(frames),1)
        c2w=torch.stack([torch.from_numpy(np.loadtxt(scene/'extrinsic'/f'{f}.txt').astype(np.float32)) for f in frames])
        c2w=torch.linalg.inv(c2w[:1])@c2w;c2w=c2w.clone();c2w[:,:3,3]*=.15
        sem,inst,depth=read_labels(scene,frames)
        rgb=read_rgb(scene,frames)
        # Only 'inputs' may enter forward_sequence. Supervision is an explicitly
        # separate mapping and never accepted by model.step's signature.
        return dict(inputs=dict(images=rgb[:2],intrinsics=intr[:2]),
            supervision=dict(rgb=rgb,depth_m=depth,semantic=sem,instance=inst,c2w=c2w,intrinsics=intr),
            metadata=record)


def move_batch(sample,device):
    def move(x):
        if torch.is_tensor(x):return x.to(device)
        if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
        return x
    return move(sample)
