"""Frozen small 4/8/16-frame RGB-only streams; annotations are posthoc only."""
import argparse,gc,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from persistent_diagnostics import StateDiagnostics

from evaluation_rng import rng_neutral

@rng_neutral
def evaluate_sequences(model,root,variant,step):
    root=Path(root);plan=json.loads((root/'SEQUENCE_PLAN.json').read_text());reports=[]
    for row in plan['sequences']:
        for length in (4,8,16):
            model.eval();model.reset();metrics=StateDiagnostics();scene=Path(row['scene_root'])
            trace=[];audit=json.loads(Path(row['data_audit']).read_text())
            for fid in row['frames'][:length]:
                for relative in ('color/%s.jpg'%fid,'panoptic/%s.png'%fid):
                    stat=(scene/relative).stat();expected=audit['files'][relative]
                    assert stat.st_size==expected['size'] and stat.st_mtime_ns==expected['mtime_ns']
                with Image.open(scene/'color'/('%s.jpg'%fid)) as image:rgb=torch.from_numpy(np.asarray(image.convert('RGB')).copy()).permute(2,0,1).float()[None].cuda()/255
                with torch.no_grad():out=model.step(rgb)
                # Open labels only after RGB-only step completes.
                with Image.open(scene/'panoptic'/('%s.png'%fid)) as image:packed=np.asarray(image).astype(np.int64)
                if packed.ndim==3:packed=packed[...,0]+256*packed[...,1]+65536*packed[...,2]
                semantic=torch.from_numpy(packed//1000-1).cuda();instance=torch.from_numpy(packed%1000).cuda()
                persistent=getattr(model.objects,'persistent_state',None)
                metrics.add(out,semantic,instance,persistent.memory.states if persistent is not None else None)
                trace.append(dict(frame=fid,IDs=out['global_ids'][out['local_prediction']['kept']].cpu().tolist(),state_count=len(persistent.memory.states) if persistent is not None else len(model.memory.used)))
                del out,rgb,semantic,instance
            reports.append(dict(scan=row['scan'],split=row['split'],length=length,diagnostics=metrics.result(),trace=trace))
            model.reset();gc.collect();torch.cuda.empty_cache()
    result=dict(status='COMPLETED',variant=variant,step=step,causal=True,RGB_only=True,reports=reports)
    from common import write
    write(root/'evaluation'/('%s_step%03d_sequences.json'%(variant,step)),result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True);p.add_argument('--variant',choices=['P0','P1a','P1b','P2a','P2b'],required=True);p.add_argument('--checkpoint');p.add_argument('--step',type=int,default=0);a=p.parse_args()
    from common import load
    model=load(a.variant,'cuda',trained=False)
    if a.checkpoint:
        from persistent_checkpoint import restore
        restore(model,a.checkpoint)
    evaluate_sequences(model,Path(a.branch),a.variant,a.step)
