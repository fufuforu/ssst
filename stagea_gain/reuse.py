"""Actual CPU geometry statistics from cached16 windows; no model forward."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from stagea_gain.common import *
from stagea_gain.metrics import unproject,normals,surface,geometry,utilization

def state(wi,index,label):
    if label=='A0':
        p=LOCAL/'full'/f'window{wi:02d}'/'BASELINE_STATE.pt';s=torch.load(p,map_location='cpu',weights_only=False)
        return p,s['gaussians'][0].numpy().astype(float),s['anchors'][0].numpy().astype(float),s
    p=SPECS[label]['evaluation']/'stage_a_states'/f'{index:04d}.pt';s=torch.load(p,map_location='cpu',weights_only=False)
    return p,s['gaussians'][0].numpy().astype(float),s['anchor_seed']['mu'][0].numpy().astype(float),s

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=RUN/'cpu_reuse16');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    selection=read(LOCAL/'windows.json');rows=[];tokens=[];proof={}
    for wi,(index,record) in enumerate(zip(selection['indices'],selection['records'])):
        evidence=DENSE/f'window{wi:02d}/DENSE_EVIDENCE.pt';e=torch.load(evidence,map_location='cpu',weights_only=False)
        depth=e['oracle_gt_depth_m'][0].numpy()[:,0].astype(float);pose=e['oracle_gt_c2w_public'][0].numpy();intr=e['known_intrinsics'][0].numpy();points=unproject(depth,pose,intr);normal=normals(points,depth)
        contexts,cn=surface(points[:2],normal[:2]);observed,on=surface(points,normal)
        for label in SPECS:
            path,g,anchor_raw,s=state(wi,index,label);g[:,:3]/=.15;g[:,4:7]/=.15;anchor=anchor_raw/4/.15
            if label!='A0':assert s['name']==record['name']
            spacing=cKDTree(anchor).query(anchor,k=7)[0][:,-1]
            stats,token,aux=geometry(g,anchor,spacing,observed,on,SPECS[label]['children'])
            from stagea_gain.metrics import coverage
            stats.update({'context_'+k:v for k,v in coverage(anchor,contexts).items()});stats.update(arm=label,room=record['scene'].split('_')[0],window=record['name'],index=index,tokens=SPECS[label]['tokens'],gs=65536,surface_voxels=len(observed),surface_context_voxels=len(contexts))
            if label=='A0':
                for split,key in [('context','context_per_gs_contribution'),('novel','novel_per_gs_contribution')]:stats.update({split+'_'+k:v for k,v in utilization(s[key].numpy(),64,aux).items()})
            rows.append(stats);tokens.extend([dict(arm=label,room=stats['room'],window=stats['window'],**r) for r in token]);proof[str(path)]=sha(path)
        proof[str(evidence)]=sha(evidence);print('completed window',wi,record['name'],flush=True)
        csvwrite(a.out/'GEOMETRY_WINDOWS.csv',rows)
    csvwrite(a.out/'TOKEN_GEOMETRY.csv',tokens);write(a.out/'PROVENANCE.json',dict(files_sha256=proof,units='GS public /.15; anchors internal /4/.15; GT metric depth; GT c2w translations public /.15; pixel centers+.5',samples=16,physical_rooms=8,source='Checkpoint-derived frozen states; no optimization or new inference',GT_surface='2cm voxel samples of observed GT depth surfaces only; no claim of complete mesh coverage',normalization='Token RMS spread divided by common sixth-neighbor anchor spacing; not original decoder radius',missing='A1/A2 exact contributions require renderer replay'))
    write(a.out/'COMPLETE.json',dict(status='CPU_GEOMETRY_REUSE_COMPLETE',windows=16,rooms=8,arms=3))
if __name__=='__main__':main()
