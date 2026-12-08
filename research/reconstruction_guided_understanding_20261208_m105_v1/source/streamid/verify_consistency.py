"""Bounded multi-scene GPU regression for the parallel/cache consistency fix."""
import argparse,json,time,traceback
from pathlib import Path
import torch
from .backbone import FrozenStreamVGGT
from .config import Config
from .model import Model
from .data import SequenceDataset,move_batch
from .gpu_preflight import correctness,write


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--run',required=True)
    args=p.parse_args();root=Path(args.root);run=Path(args.run);run.mkdir(parents=True,exist_ok=True)
    if (run/'STARTED.json').exists():raise RuntimeError('Use a new regression directory')
    write(run/'STARTED.json',dict(training=False,purpose='All four prior clips plus independent physical scenes'))
    try:
        torch.set_num_threads(4);torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        w=json.loads((root/'weights/VERIFIED.json').read_text())
        backbone=FrozenStreamVGGT(w['path'],w['sha256']).cuda();torch.manual_seed(42)
        model=Model(Config(),backbone).cuda().eval();records=[]
        for split in ('train','val'):
            data=SequenceDataset('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/object_guided_streaming_b2_20261126/sequence_manifest.json',split,
                '/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/object_guided_streaming_b2_20261126/data_cache')
            seen=set();scans=set()
            for i,row in enumerate(data.records):
                physical_scene=row['scene'].rsplit('_',1)[0]
                if row['scene'] in scans:continue
                if len(scans)>=2 and physical_scene in seen:continue
                seen.add(physical_scene);scans.add(row['scene']);batch=move_batch(data[i],'cuda')
                dest=run/f'{split}_{i}';dest.mkdir()
                write(dest/'CLIP.json',dict(split=split,index=i,metadata=row))
                torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
                passed=True
                try:correctness(model,batch['inputs']['images'],dest)
                except AssertionError:passed=False
                records.append(dict(split=split,index=i,scene=row['scene'],passed=passed,
                    seconds=time.perf_counter()-tick,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
                write(run/'PROGRESS.json',records);del batch
                if len(seen)==2:break
        passed=all(row['passed'] for row in records)
        write(run/'COMPLETE.json',dict(passed=passed,clips=records,gpu=torch.cuda.get_device_name(),
            backbone_attention_backend='MATH, FP32',training=False,optimizer_step_verified=False,
            feature_criterion='Raw and LayerNorm relative L2 <= 1e-5; normalized max abs <= 1e-3; raw allclose retained',
            dense_pointmap_criterion='Relative L2 <= 1e-5; max displacement / scene RMS distance <= 1e-3; strict checks retained',
            task_output_criterion='atol=rtol=1e-4; XYZ Euclidean displacement; other outputs elementwise; source indices exact',
            anchor_sampling=model.c.anchor_sampling))
        if not passed:raise AssertionError('One or more multi-scene consistency checks failed')
    except Exception as error:
        write(run/'FAILED.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
