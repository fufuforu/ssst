"""Minimal processed ScanNet reader: geometry generation can read Context RGB/K only."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image


def scene_path(root, record):
    root=Path(root)
    paths=[root/split/record['scene'] for split in ('train','val')]
    found=[p for p in paths if p.is_dir()]
    if len(found)!=1:raise ValueError(f'Expected exactly one scene: {record["scene"]}')
    return found[0]


def read_rgb(scene, frames):
    images=[]
    for frame in frames:
        with Image.open(scene/'color'/f'{frame}.jpg') as im:
            rgb=np.asarray(im.convert('RGB')).copy()
        if rgb.shape!=(256,256,3):raise ValueError('Expected processed256, no silent resizing')
        images.append(torch.from_numpy(rgb).permute(2,0,1).float()/255.)
    return torch.stack(images)[None]


def read_k(scene, count):
    k=np.loadtxt(scene/'intrinsic.txt').astype(np.float32)
    return torch.tensor([k[0,0],k[1,1],k[0,2],k[1,2]]).repeat(1,count,1)


def read_context(root, record):
    scene=scene_path(root,record)
    return dict(rgb=read_rgb(scene,record['context']),intrinsics=read_k(scene,2))


def read_supervision(root, record, evaluation=False):
    """Training never opens depth files. This output never enters the model."""
    scene=scene_path(root,record);frames=record['context']+record['novel']
    c2w=torch.stack([torch.from_numpy(np.loadtxt(scene/'extrinsic'/f'{f}.txt').astype(np.float32)) for f in frames])
    c2w=torch.linalg.inv(c2w[0])[None]@c2w
    c2w[:,:3,3]*=.15
    result=dict(rgb=read_rgb(scene,frames),cameras=torch.linalg.inv(c2w).transpose(-1,-2)[None],intrinsics=read_k(scene,len(frames)))
    if evaluation:
        depths=[]
        for f in frames:
            with Image.open(scene/'depth'/f'{f}.png') as im:depths.append(torch.from_numpy(np.asarray(im).astype(np.float32))/1000.)
        result['depth_m']=torch.stack(depths)[None,:,None]
    return result
