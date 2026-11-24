"""Common GT-defined image tiles; paired errors from existing frozen PNG exports."""
import argparse,csv
from pathlib import Path
import numpy as np
from PIL import Image
from stagea_gain.common import *
from stagea_gain.metrics import region_rows

def process(records,out):
    out.mkdir(exist_ok=False,parents=True);file=out/'REGIONS.csv';writer=None;views=0
    with file.open('w') as stream:
        for rec in records:
            name=rec['name'];room=name.split('_')[0]
            for vi,frame in enumerate(rec['frame_ids'][2:],start=2):
                stem=name.split('_context')[0]+'_'+str(frame)+'.png';gtroot=SPECS['A0']['evaluation']/'all'/name
                gt=np.asarray(Image.open(gtroot/'rgb_gt'/stem).convert('RGB'),float)/255;depth=np.asarray(Image.open(gtroot/'depth_gt'/stem),float)/1000
                predictions={}
                for arm,spec in SPECS.items():
                    root=spec['evaluation']/'all'/name
                    predictions[arm]=(np.asarray(Image.open(root/'rgb'/stem).convert('RGB'),float)/255,np.asarray(Image.open(root/'depth'/stem),float)/1000)
                rows=region_rows(gt,depth,predictions,name,room,vi,intrinsics=np.asarray(rec['GT_intrinsics'])[vi])
                if writer is None:writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader()
                writer.writerows(rows);views+=1
            if views%100==0:stream.flush();print('Novel views processed',views,flush=True)
    write(out/'COMPLETE.json',dict(status='REGION_MAPS_COMPLETE',windows=len(records),novel_views=views,rooms=len({r['name'].split('_')[0] for r in records}),tile_pixels=32*32,appearance_features='Oracle Novel RGB gradient',geometry_features='Oracle GT depth edges and within-view normals; no hidden layers',depth_units='Original raw-depth PNG millimeters /1000, unaligned; source PNG clips at65.535m; no per-frame scale fit'))
    from stagea_gain.region_analysis import analyze
    analyze(out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--scope',choices=['reuse16','full'],required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    data=[read(s['evaluation']/'export_complete.json') for s in SPECS.values()];indices=[{r['name']:r for r in d['records']} for d in data]
    assert all(d.keys()==indices[0].keys() for d in indices)
    for name,ref in indices[0].items():
        for other in indices[1:]:
            assert ref['frame_ids']==other[name]['frame_ids'] and ref['hashes']==other[name]['hashes']
            assert ref['GT_render_cam_view']==other[name]['GT_render_cam_view'] and ref['GT_intrinsics']==other[name]['GT_intrinsics']
    records=data[0]['records']
    if a.scope=='reuse16':
        names={r['name'] for r in read(LOCAL/'windows.json')['records']};records=[r for r in records if r['name'] in names];assert len(records)==16
    else:assert len(records)==1860
    process(records,a.out)
if __name__=='__main__':main()
