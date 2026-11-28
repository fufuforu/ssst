"""Reuse verified V1 packs, retain C1 T1 C2 T2 C3 T3 C4 and check depth overlap."""
import json
from pathlib import Path
import numpy as np
import torch
from streaming_v1.data import SequenceDataset as PreviousDataset,read_rgb,read_labels,stage_pack,move_batch


@torch.no_grad()
def target_overlap(depth,camera,k,target,context,tolerance,stride=8):
    h,w=depth.shape[-2:]
    y,x=torch.meshgrid(torch.arange(0,h,stride),torch.arange(0,w,stride),indexing='ij')
    z=depth[target,0,y,x];valid=z>0
    uv=torch.stack((x+.5,y+.5),-1)
    xy=(uv-k[target,2:])/k[target,:2]
    point=torch.cat((xy,torch.ones_like(xy[...,:1])),-1)*z[...,None]
    world=point@camera[target,:3,:3].T+camera[target,:3,3]
    covered=torch.zeros_like(valid)
    for view in context:
        local=(world-camera[view,:3,3])@camera[view,:3,:3]
        d=local[...,2]
        pixel=local[...,:2]/d.clamp_min(1e-6)[...,None]*k[view,:2]+k[view,2:]
        ix=pixel[...,0].long();iy=pixel[...,1].long()
        inside=(d>0)&(pixel[...,0]>=0)&(pixel[...,1]>=0)&(pixel[...,0]<w)&(pixel[...,1]<h)
        truth=depth[view,0,iy.clamp(0,h-1),ix.clamp(0,w-1)]
        covered|=inside&(truth>0)&((d-truth).abs()<=tolerance)
    return float((covered&valid).sum()/valid.sum().clamp_min(1))


class Dataset(PreviousDataset):
    def __init__(self,manifest,split,cache,config):
        super().__init__(manifest,split,cache);self.c=config
    def __getitem__(self,index):
        record=dict(self.records[index])
        if 'scene_root' in record:
            scene=Path(record['scene_root'])
            audit=json.loads(Path(record['data_audit']).read_text())
            if scene!=Path(audit['root']):raise ValueError('Scene audit identity mismatch')
            for fid in record['context']+record['target']:
                for folder,suffix in [('color','jpg'),('depth','png'),('panoptic','png'),('extrinsic','txt')]:
                    relative=f'{folder}/{fid}.{suffix}';expected=audit['files'][relative];s=(scene/relative).stat()
                    if s.st_size!=expected['size'] or s.st_mtime_ns!=expected['mtime_ns']:
                        raise ValueError('Audited source frame changed: '+relative)
            expected=audit['files']['intrinsic.txt'];s=(scene/'intrinsic.txt').stat()
            if s.st_size!=expected['size'] or s.st_mtime_ns!=expected['mtime_ns']:raise ValueError('Audited K changed')
        else:scene=stage_pack(record,self.cache)
        contexts=record['context'];targets=record['target'][:3]
        if not all(contexts[i]<targets[i]<contexts[i+1] for i in range(3)):
            raise ValueError('Manifest is not C1 T1 C2 T2 C3 T3 C4')
        frames=contexts+targets
        matrix=np.loadtxt(scene/'intrinsic.txt').astype(np.float32)
        k=torch.tensor([matrix[0,0],matrix[1,1],matrix[0,2],matrix[1,2]]).repeat(7,1)
        camera=torch.stack([torch.from_numpy(np.loadtxt(scene/'extrinsic'/f'{f}.txt').astype(np.float32)) for f in frames])
        camera=torch.linalg.inv(camera[:1])@camera
        semantic,instance,depth=read_labels(scene,frames)
        # Geometry overlap uses GT only to select valid supervision cameras.
        overlap=record.get('target_overlap')
        if overlap is None:
            overlap=[target_overlap(depth,camera,k,4+i,range(i+2),self.c.overlap_depth_tolerance_m) for i in range(3)]
        eligible=torch.tensor([v>=self.c.target_overlap_min for v in overlap])
        camera=camera.clone();camera[:,:3,3]*=self.c.units_per_meter
        rgb=read_rgb(scene,frames)
        record.update(context=contexts,target=targets,target_overlap=overlap,novel_eligible=eligible.tolist())
        return dict(inputs=dict(images=rgb[:4],intrinsics=k[:4]),
                    supervision=dict(rgb=rgb,depth_m=depth,semantic=semantic,instance=instance,
                                     c2w=camera,intrinsics=k,novel_eligible=eligible),metadata=record)


def scopes(step,eligible):
    result={'current':[step]}
    if step:result['history']=list(range(step))
    novel=[4+i for i in range(step) if bool(eligible[i])]
    if novel:result['novel']=novel
    return result
