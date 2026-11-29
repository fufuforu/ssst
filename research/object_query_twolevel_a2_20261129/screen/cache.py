"""Shared frozen A2 streaming reconstruction, current-only semantic observations."""
import json,os,time,traceback
from pathlib import Path
import torch
from .native import ROOT,Provider,load_a2,LiveReconstruction


def cpu_tree(x):
    if torch.is_tensor(x):return x.detach().cpu()
    if isinstance(x,dict):return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu_tree(v) for v in x]
    return x


def atomic_save(value,path):
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)


def work(rank,world):
    from b2.config import Config
    from b2.data import Dataset,move_batch,scopes
    torch.cuda.set_device(rank);torch.set_num_threads(4)
    out=ROOT/'cache';start=time.monotonic();model,identity=load_a2()
    # load_a2 installs pinned A2 paths and renderer before dependency imports.
    from native_scannet.core import ssim_loss
    import lpips
    provider=Provider(model)
    reconstruction=LiveReconstruction(model).eval().requires_grad_(False)
    perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
    config=Config(**json.loads((ROOT/'variants/b2/config.json').read_text()))
    protocol=json.loads((ROOT/'protocol.json').read_text());cohort=json.loads((ROOT/'cohort.json').read_text())
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    identity['rank']=rank;(out/f'A2_SOURCE_rank{rank}.json').write_text(json.dumps(identity,indent=2)+'\n')
    tasks=[(split,local,item) for split,items in cohort.items() for local,item in enumerate(items)];completed=[]
    datasets={split:Dataset(Path(protocol['manifest']),split,ROOT/'data_cache',config) for split in cohort}
    for number,(split,local,item) in enumerate(tasks):
        if number%world!=rank:continue
        path=out/f'{split}_{local:03d}.pt'
        if path.exists():raise RuntimeError('Refuse to replace existing feature cache')
        batch=move_batch(datasets[split][item['index']],'cuda');frames=[];camera=None;state=None;renders=[];measurements={}
        with torch.no_grad():
            for t in range(4):
                image=batch['inputs']['images'][t:t+1];k=batch['inputs']['intrinsics'][t:t+1]
                obs=provider.observe(image,k,None if not t else batch['inputs']['images'][t-1:t],
                    None if not t else batch['inputs']['intrinsics'][t-1:t],camera)
                if not provider.native_parity_verified:provider.candidate(obs)
                camera=obs['camera'];frame={key:obs[key] for key in ['camera','k','depth','pointmap','semantic','masks','mask_scores']}
                frame['native_observation']=obs
                with torch.autocast('cuda',dtype=torch.bfloat16):f,gs,decoded,_,state=reconstruction.step(frame,state)
                f.update(scene_gs=gs,scene_decoded=decoded)
                if not (split=='train' and local<16):f.pop('native_observation',None)
                cached=cpu_tree(f);cached['anchor_latent']=cached['decoded'];frames.append(cached)
                truth=batch['supervision']
                for name,views in scopes(t,truth['novel_eligible']).items():
                    rows=[]
                    for v in views:
                        r=model.metric_gs.render(gs,torch.linalg.inv(truth['c2w'][v:v+1][None]).transpose(-1,-2),gs.new_zeros(3),truth['intrinsics'][v:v+1][None])
                        pred=r['images_pred'].clamp(0,1);target=truth['rgb'][v:v+1][None]
                        mse=(pred-target).square().mean();psnr=float(-10*mse.clamp_min(1e-12).log10())
                        ssim=float(1-2*ssim_loss(pred.flatten(0,1),target.flatten(0,1)))
                        lp=float(perceptual(pred.flatten(0,1).float()*2-1,target.flatten(0,1).float()*2-1).mean())
                        rows.append(dict(psnr=psnr,ssim=ssim,lpips=lp))
                    for key in rows[0]:measurements[f'frozen_reconstruction/step{t+1}/{name}_{key}']=sum(row[key] for row in rows)/len(rows)
                    if name=='current':renders.append(rows[0]['psnr'])
                for key in ['psnr','ssim','lpips']:
                    current=measurements[f'frozen_reconstruction/step{t+1}/current_{key}']
                    history=measurements.get(f'frozen_reconstruction/step{t+1}/history_{key}',0.)
                    measurements[f'frozen_reconstruction/step{t+1}/context_{key}']=(current+t*history)/(t+1)
        # Every cached prefix is the redecoded complete scene at that timestep.
        blob=dict(frames=frames,supervision=cpu_tree(batch['supervision']),metadata=batch['metadata'],reconstruction_psnr=renders,
            frozen_reconstruction_metrics=measurements,A2_source_sha256=identity['sha256'],admission=False,
            expected_prefix_gs=[16384,32768,49152,65536],persistent_semantic_state=False,input_views=2)
        assert [f['gs'].shape[1] for f in frames]==[16384]*4
        assert [f['scene_gs'].shape[1] for f in frames]==[16384,32768,49152,65536]
        assert [f['candidate_evidence'].shape[1] for f in frames]==[16384]*4
        atomic_save(blob,path);completed.append(str(path))
        print(json.dumps(dict(event='cache_window',rank=rank,split=split,local=local,psnr=renders)),flush=True)
        del frames,blob,batch,state,gs,decoded
    (out/f'COMPLETE_rank{rank}.json').write_text(json.dumps(dict(status='PASSED',rank=rank,windows=completed,
        seconds=time.monotonic()-start,native_first_frame_parity=provider.native_parity_verified,A2=identity),indent=2)+'\n')


if __name__=='__main__':
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    try:work(rank,world)
    except Exception:
        (ROOT/'cache'/f'FAILED_rank{rank}.json').write_text(json.dumps(dict(status='FAILED',traceback=traceback.format_exc()),indent=2)+'\n');raise
