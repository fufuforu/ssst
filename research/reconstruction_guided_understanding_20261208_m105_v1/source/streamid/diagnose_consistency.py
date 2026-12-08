"""Capture real parallel/cache inputs and isolate numerical/selection errors.

Engineering diagnosis only: no optimizer, target features, or training job.
"""
import argparse,json,time,traceback
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from .backbone import FrozenStreamVGGT
from .config import Config
from .data import SequenceDataset,move_batch
from .model import Model
from .anchors import seed_anchors
from . import reconstruction as reconstruction_module


def write(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def cpu(value):
    if torch.is_tensor(value):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu(v) for v in value]
    return value


def frame(value,t):
    if torch.is_tensor(value):return value[:,t:t+1]
    if isinstance(value,dict):return {k:frame(v,t) for k,v in value.items()}
    if isinstance(value,list):return [frame(v,t) for v in value]
    return value


def concatenate(rows):
    if torch.is_tensor(rows[0]):return torch.cat(rows,1)
    if isinstance(rows[0],dict):return {k:concatenate([row[k] for row in rows]) for k in rows[0]}
    if isinstance(rows[0],list):return [concatenate([row[i] for row in rows]) for i in range(len(rows[0]))]
    return rows[0]


def statistics(x,y):
    x=x.detach().double().cpu();y=y.detach().double().cpu()
    error=(x-y).abs()
    return dict(max_abs=float(error.max()),rms_error=float(error.square().mean().sqrt()),
        reference_rms=float(x.square().mean().sqrt()),
        relative_l2=float((x-y).norm()/x.norm().clamp_min(1e-30)),
        allclose_1e4=bool(torch.allclose(x,y,atol=1e-4,rtol=1e-4)),
        unequal_elements=int((x!=y).sum()),elements=x.numel())


def compare(x,y,prefix=''):
    report={}
    if torch.is_tensor(x):return {prefix:statistics(x,y)}
    if isinstance(x,dict):
        for k,v in x.items():report.update(compare(v,y[k],prefix+'/'+k))
    if isinstance(x,list):
        for i,v in enumerate(x):report.update(compare(v,y[i],prefix+'/'+str(i)))
    return report


class Trace:
    def __init__(self,backbone):
        self.mode='parallel';self.t=0;self.reference={};self.report={};self.handles=[]
        agg=backbone.aggregator
        modules={'dino.patch_conv':agg.patch_embed.patch_embed.proj,'dino.output':agg.patch_embed}
        for i,block in enumerate(agg.patch_embed.blocks):modules[f'dino.block{i:02d}']=block
        for kind in ('frame_blocks','global_blocks'):
            for i,block in enumerate(getattr(agg,kind)):modules[f'{kind}.{i:02d}']=block
        for name,module in modules.items():self.handles.append(module.register_forward_hook(self.hook(name)))

    def hook(self,name):
        def record(module,args,output):
            value=output['x_norm_patchtokens'] if isinstance(output,dict) else output[0] if isinstance(output,tuple) else output
            if value.ndim==4:value=value.flatten(2).transpose(1,2)
            # B=1 diagnostic: frame/DINO batches and flattened global tokens
            # can both be reshaped to [1,T,P,D].
            count=4 if self.mode=='parallel' else 1
            value=value.detach().reshape(1,count,-1,value.shape[-1]).cpu()
            if self.mode=='parallel':self.reference[name]=value
            else:self.report.setdefault(name,[]).append(statistics(self.reference[name][:,self.t:self.t+1],value))
        return record

    def close(self):
        for handle in self.handles:handle.remove()


def seed(geometry):
    b,t,h,w,_=geometry['points'].shape
    return seed_anchors(geometry['points'].reshape(b*t,1,h,w,3),geometry['confidence'].reshape(b*t,1,h,w),
        geometry['rgb'].reshape(b*t,1,3,h,w),1024,return_source_indices=True)


def source_report(a,b):
    result=[]
    for t in range(a.shape[0]):
        same=a[t]==b[t];difference=(~same).nonzero().flatten()
        intersection=torch.isin(a[t],b[t]).sum()
        result.append(dict(frame=t,ordered_matches=int(same.sum()),count=len(a[t]),
            source_set_intersection=int(intersection),first_different_rank=int(difference[0]) if len(difference) else None))
    return result


def replay(model,geometry,fixed_seed=None):
    if fixed_seed is None:
        rec=model.reconstruction(geometry)
    else:
        with patch.object(reconstruction_module,'seed_anchors',return_value=fixed_seed):rec=model.reconstruction(geometry)
    return dict(**rec,**model.objects(rec['tokens']))


@torch.no_grad()
def run_mode(model,images,run,mode):
    run.mkdir(exist_ok=True);model.reset();trace=Trace(model.backbone)
    context=sdpa_kernel(SDPBackend.MATH) if mode=='math' else nullcontext()
    tick=time.perf_counter()
    with context:
        full=model.backbone(images[None]);trace.mode='stream'
        stream=[];model.reset()
        for t,image in enumerate(images):
            trace.t=t;stream.append(model.backbone(image[None,None],streaming=True))
        streamed=concatenate(stream);trace.close();model.reset()
        write(run/'BACKBONE_TRACE.json',trace.report)
        write(run/'BACKBONE_ERRORS.json',compare(full,streamed))
        # Persist real geometry for CPU investigation even if a later replay fails.
        torch.save(dict(parallel=cpu(full),streaming=cpu(streamed)),run/'geometry_pairs.pt')
        del trace
        base_seed=seed(full);stream_seed=seed(streamed)
        write(run/'ANCHOR_SOURCE.json',source_report(base_seed[3],stream_seed[3]))
        baseline=replay(model,full)
        ordinary=concatenate([replay(model,frame(streamed,t)) for t in range(4)])
        write(run/'RAW_PIPELINE_ERRORS.json',compare(baseline,ordinary))
        del ordinary
        # Same geometry, independent B*T vs B=1 processing: pure downstream test.
        identical=concatenate([replay(model,frame(full,t)) for t in range(4)])
        write(run/'IDENTICAL_GEOMETRY_REPLAY.json',compare(baseline,identical));del identical
        # Same exact seed positions/radii/colors/indices, actual cache features:
        # separate discrete anchor choice from continuous downstream effects.
        fixed=concatenate([replay(model,frame(streamed,t),tuple(v[t:t+1] for v in base_seed)) for t in range(4)])
        write(run/'FIXED_PLAN_REPLAY.json',compare(baseline,fixed));del fixed,baseline
        write(run/'COMPLETE.json',dict(mode=mode,seconds=time.perf_counter()-tick,training=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--run',required=True)
    args=p.parse_args();root=Path(args.root);run=Path(args.run);run.mkdir(parents=True,exist_ok=True)
    if (run/'STARTED.json').exists():raise RuntimeError('Use a new diagnostic attempt')
    write(run/'STARTED.json',dict(purpose='Numerical/anchor consistency diagnosis; no training'))
    try:
        torch.set_num_threads(4);torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        weights=json.loads((root/'weights/VERIFIED.json').read_text())
        backbone=FrozenStreamVGGT(weights['path'],weights['sha256']).cuda();torch.manual_seed(42)
        model=Model(Config(),backbone).cuda().eval()
        data=SequenceDataset('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/object_guided_streaming_b2_20261126/sequence_manifest.json','train',
            '/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/object_guided_streaming_b2_20261126/data_cache')
        images=move_batch(data[0],'cuda')['inputs']['images']
        write(run/'INITIALIZATION.json',dict(gpu=torch.cuda.get_device_name(),config=model.c.to_dict(),clip=data.records[0]))
        for mode in ('default','math'):
            run_mode(model,images,run/mode,mode)
        write(run/'COMPLETE.json',dict(completed_modes=['default','math'],training=False))
    except Exception as error:
        write(run/'FAILED.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
