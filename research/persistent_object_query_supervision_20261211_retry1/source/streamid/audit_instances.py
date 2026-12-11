"""Count distinct Thing IDs across every available cached panoptic frame per scan."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image


def run(manifest,cache,output):
    data=json.loads(Path(manifest).read_text());scenes={}
    for row in data['records']: scenes[row['scene']]=row
    rows=[];missing=[];frame_max=0;conflicts=[]
    for scene,row in sorted(scenes.items()):
        directory=Path(cache)/row['pack_sha256']/row['split']/scene/'panoptic'
        files=sorted(directory.glob('*.png'))
        if not files: missing.append(scene);continue
        seen={};max_visible=0
        for file in files:
            with Image.open(file) as image: packed=np.asarray(image).astype(np.int64)
            if packed.ndim==3: packed=packed[...,0]+256*packed[...,1]+65536*packed[...,2]
            values=np.unique(packed);count=0
            for value in values:
                cls=int(value//1000-1);iid=int(value%1000)
                if 2<=cls<20 and iid>0:
                    count+=1
                    if iid in seen and seen[iid]!=cls: conflicts.append(dict(scene=scene,id=iid,classes=[seen[iid],cls]))
                    seen[iid]=cls
            max_visible=max(max_visible,count)
        rows.append(dict(scene=scene,split=row['split'],frames=len(files),thing_instances=len(seen),max_visible_thing_instances=max_visible))
        frame_max=max(frame_max,max_visible)
    maximum=max((r['thing_instances'] for r in rows),default=0)
    result=dict(scope='All cached panoptic frames of scans in existing 4+4 sequence manifest; lower bound on uncached/full ScanNet scene instance count',
        scenes=rows,missing_scenes=missing,id_class_conflicts=conflicts,max_observed_scene_instances=maximum,
        max_visible_frame_instances=frame_max,capacity_256_covers_observed=maximum<=256,
        full_scannet_scene_capacity_certified=False)
    Path(output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('scenes','missing_scenes','id_class_conflicts')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);parser.add_argument('--cache',required=True);parser.add_argument('--output',required=True)
    run(**vars(parser.parse_args()))
