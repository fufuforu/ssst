# SPDX-License-Identifier: Apache-2.0
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .config import Config
from .factory import build_a2,SHA
from .data import SequenceDataset,move_batch
from .losses import ssim
from .metrics import SegmentationMetrics,IdentityMetrics
from .visualize import save_maps


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    saved=torch.load(a.checkpoint,map_location='cpu',mmap=True,weights_only=False)
    if saved['baseline_sha256']!=SHA:raise ValueError('Wrong baseline identity')
    model=build_a2(Config(**saved['config']));model.load_state_dict(saved['model'],strict=True);model.eval();del saved
    import lpips
    perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
    dataset=SequenceDataset(a.manifest,'val',a.cache)
    accum={(t,scope):SegmentationMetrics() for t in range(4) for scope in ('context','target')}
    numeric={(t,scope):[] for t in range(4) for scope in ('context','target')};identity=[]
    log=(a.output/'windows.jsonl').open('x')
    with torch.no_grad():
        for index in range(min(len(dataset),a.limit or len(dataset))):
            batch=move_batch(dataset[index],'cuda');gt=batch['supervision'];state=model.init_state();tracker=IdentityMetrics()
            for t in range(4):
                torch.cuda.synchronize();start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred,state=model.step(batch['inputs']['images'][t:t+1],batch['inputs']['intrinsics'][t:t+1],state)
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                for scope,ids in [('context',list(range(t+1))),('target',list(range(4,8)))]:
                    render=model.render(pred,gt['c2w'][ids][None],gt['intrinsics'][ids][None])
                    rgb=render['images_pred'].clamp(0,1);truth=gt['rgb'][ids][None]
                    mse=(rgb-truth).square().flatten(2).mean(-1)
                    dep=render['depths_pred']/.15;dgt=gt['depth_m'][ids][None];mask=(dgt>0)&torch.isfinite(dep)
                    row=dict(index=index,views=t+1,scope=scope,PSNR=float((-10*mse.clamp_min(1e-12).log10()).mean()),
                        SSIM=float(1-2*ssim(rgb.flatten(0,1),truth.flatten(0,1))),
                        LPIPS=float(perceptual(rgb.flatten(0,1)*2-1,truth.flatten(0,1)*2-1).mean()),
                        AbsRel=float(((dep[mask]-dgt[mask]).abs()/dgt[mask]).mean()) if mask.any() else None,
                        Depth_RMSE=float((dep[mask]-dgt[mask]).square().mean().sqrt()) if mask.any() else None,
                        generation_seconds=seconds,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                        tokens=pred['num_tokens'],gaussians=pred['gaussians'].shape[1],objects=int(pred['active_mask'].sum()))
                    numeric[t,scope].append(row);log.write(json.dumps(row)+'\n');log.flush()
                    probability,classes=pred['p_class'][0,:,:18].max(-1)
                    scores={int(pred['object_ids'][0,q])+1:float(probability[q]) for q in range(len(classes)) if pred['active_mask'][0,q]}
                    accum[t,scope].add(render['semantic'][0],render['instance'][0],gt['semantic'][ids],gt['instance'][ids],scores,classes)
                    if scope=='context':tracker.add(render['semantic'][0,-1],render['instance'][0,-1],gt['semantic'][t],gt['instance'][t])
                    # Same first independent Target camera for all four prefix views.
                    if index<3 and scope=='target':
                        folder=a.output/'visuals'/f'window{index:04d}';folder.mkdir(parents=True,exist_ok=True)
                        save_maps(folder,f'view{t+1}',rgb[0,0].permute(1,2,0).cpu().numpy(),
                            dep[0,0,0].cpu().numpy(),render['semantic'][0,0].cpu().numpy(),
                            render['instance'][0,0].cpu().numpy(),render['panoptic'][0,0].cpu().numpy())
                        np.savez_compressed(folder/f'view{t+1}_scene.npz',depth=dep[0,0,0].cpu().numpy(),
                            semantic=render['semantic'][0,0].cpu().numpy(),instance=render['instance'][0,0].cpu().numpy(),
                            panoptic=render['panoptic'][0,0].cpu().numpy(),anchors=state.spatial.anchor_centers[0].cpu().numpy(),
                            creation_step=state.spatial.creation_step[0].cpu().numpy(),object_ids=state.objects.object_ids.cpu().numpy())
                del pred
            identity.append(tracker.result())
    result={}
    for (t,scope),records in numeric.items():
        keys=('PSNR','SSIM','LPIPS','AbsRel','Depth_RMSE','generation_seconds','peak_gpu_bytes','tokens','gaussians','objects')
        result[f'{t+1}view_{scope}']={key:float(np.mean([r[key] for r in records if r[key] is not None])) for key in keys}
        result[f'{t+1}view_{scope}'].update(accum[t,scope].result())
    result.update(status='PASSED',windows=min(len(dataset),a.limit or len(dataset)),full_evaluation=not bool(a.limit),
        identity=identity,metric_implementation='V1 explicit metrics; not asserted bit-equivalent to legacy SIU3R evaluator',
        depth_protocol='fixed metric public units / .15, no GT scale fitting',
        target_protocol='same four independent Targets at every prefix',
        budget_confound='more views also increase spatial token and Gaussian counts')
    (a.output/'COMPLETE.json').write_text(json.dumps(result,indent=2)+'\n');log.close()


if __name__=='__main__':main()
