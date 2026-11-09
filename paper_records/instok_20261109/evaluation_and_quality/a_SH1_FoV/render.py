import os,sys,shutil
from common import BASE,ARTIFACT,read,write,sha,verify
sys.path.insert(0,str(BASE/'official_source'))
import torch,numpy as np
from PIL import Image
from fov_adapter import render

def main():
    verify();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    smoke=sys.argv[1]=='smoke_render';shard=int(os.environ.get('SLURM_ARRAY_TASK_ID','0'));scope='smoke' if smoke else 'shard_%02d'%shard
    folder=ARTIFACT/scope;gen=read(folder/'GENERATION_COMPLETE.json');assert gen['status']=='PASSED'
    if not smoke:assert read(BASE/'SMOKE_PASSED.json')['status']=='PASSED'
    out=folder/'FoV'/'all';out.mkdir(parents=True,exist_ok=False);rows=[]
    for row in gen['records']:
        path=folder/'payloads'/(str(row['index'])+'.pt');assert sha(path)==row['payload_sha256']
        payload=torch.load(path,map_location='cpu',weights_only=False);assert payload['name']==row['name'];g=payload['g'][0].cuda()
        source=folder/'fullK'/'all'/row['name'];target=out/row['name']
        shutil.copytree(source,target,copy_function=os.link,ignore=shutil.ignore_patterns('rgb','depth'))
        for sub in ['rgb','depth']:(target/sub).mkdir()
        frusta=[]
        for v,f in enumerate(payload['frame_ids']):
            rgb,depth,audit=render(g,payload['cam_view'][0,v].cuda(),payload['intrinsics'][0,v].cuda());frusta.append(audit)
            fn=row['name'].split('_context')[0]+'_'+str(f)+'.png'
            rgb_np=(rgb.float().cpu().numpy().transpose(1,2,0)*255.+.5).astype(np.uint8)
            depth_np=((depth.float().cpu().numpy()/.15).clip(0,65.535)*1000.+.5).astype(np.uint16)
            assert depth_np.any(), (row['name'],f)
            Image.fromarray(rgb_np).save(target/'rgb'/fn);Image.fromarray(depth_np).save(target/'depth'/fn)
        # Only RGB/depth predictions may differ. Every GT and semantic artifact must match.
        unchanged={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file() and p.relative_to(source).parts[0] not in ['rgb','depth']}
        assert all(sha(target/p)==d for p,d in unchanged.items())
        assert sha(path)==row['payload_sha256']
        rows.append(dict(**row,frusta=frusta,unchanged_artifact_count=len(unchanged)))
        write(folder/'RENDER_PROGRESS.json',dict(completed=len(rows),total=len(gen['records']),last=row['name']))
        if len(rows)%25==0:print('FOV',scope,len(rows),flush=True)
        del g,payload
    write(folder/'RENDER_COMPLETE.json',dict(status='PASSED',records=rows,windows=len(rows),output=str(out),parameter_updates=0))
    if smoke:
        import pipeline
        pipeline.score(True)
        write(BASE/'SMOKE_PASSED.json',dict(status='PASSED',windows=len(rows),finite_official_SH1_FoV=True,paired_fullK_scored=True,parameter_updates=0))
if __name__=='__main__':main()
