import argparse,hashlib,json,os,time,traceback
from pathlib import Path
import torch
from .native import ROOT,Provider,load_a2


def cpu_tree(x):
    if torch.is_tensor(x):return x.detach().cpu()
    if isinstance(x,dict):return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu_tree(v) for v in x]
    return x


def atomic_save(value,path):
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)


def work(rank,world):
    from b2.config import Config
    from b2.data import Dataset,move_batch
    from streaming_v1.rendering import A2Renderer
    torch.cuda.set_device(rank);torch.set_num_threads(4)
    out=ROOT/'cache';start=time.monotonic()
    model,identity=load_a2();provider=Provider(model);renderer=A2Renderer(model.metric_gs)
    config=Config(**json.loads((ROOT/'variants/b2/config.json').read_text()))
    protocol=json.loads((ROOT/'protocol.json').read_text());cohort=json.loads((ROOT/'cohort.json').read_text())
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    identity['rank']=rank
    (out/f'A2_SOURCE_rank{rank}.json').write_text(json.dumps(identity,indent=2)+'\n')
    tasks=[(split,local,item) for split,items in cohort.items() for local,item in enumerate(items)]
    completed=[]
    for number,(split,local,item) in enumerate(tasks):
        if number%world!=rank:continue
        path=out/f'{split}_{local:03d}.pt'
        if path.exists():raise RuntimeError('Refuse to replace existing feature cache')
        dataset=Dataset(Path(protocol['manifest']),split,ROOT/'data_cache',config)
        batch=move_batch(dataset[item['index']],'cuda')
        frames=[];all_gs=[];camera=None
        with torch.no_grad():
            for t in range(4):
                image=batch['inputs']['images'][t:t+1];k=batch['inputs']['intrinsics'][t:t+1]
                obs=provider.observe(image,k,None if not t else batch['inputs']['images'][t-1:t],
                    None if not t else batch['inputs']['intrinsics'][t-1:t],camera)
                current=provider.candidate(obs);camera=obs['camera'];all_gs.append(current['gs'])
                gs=torch.cat(all_gs,1)
                e,m=renderer.lift(obs['semantic'],current['gs'],camera,k)
                if not t:fe,fm=e,m
                else:fe,fm=renderer.lift(obs['semantic'],gs,camera,k)
                n=1024*(t+1)
                frame=dict(current,camera=camera,k=k,depth=obs['depth'],pointmap=obs['pointmap'],
                    semantic=obs['semantic'],masks=obs['masks'],mask_scores=obs['mask_scores'],
                    candidate_evidence=e.reshape(1,1024,16,256).mean(2),candidate_mass=m,
                    full_evidence=fe.reshape(1,n,16,256).mean(2),full_mass=fm)
                # Native2048 decoded tokens remain FP32: no quantization is
                # introduced between the frozen decoder and trainable heads.
                if split=='train' and local<16:frame['native_observation']=obs
                cached=cpu_tree(frame);cached['anchor_latent']=cached['decoded']
                frames.append(cached)
            renders=[]
            for t in range(4):
                g=torch.cat(all_gs[:t+1],1)
                r=model.metric_gs.render(g,torch.linalg.inv(batch['supervision']['c2w'][t:t+1][None]).transpose(-1,-2),g.new_zeros(3),batch['supervision']['intrinsics'][t:t+1][None])
                mse=(r['images_pred'].clamp(0,1)-batch['supervision']['rgb'][t:t+1][None]).square().mean()
                renders.append(float(-10*mse.clamp_min(1e-12).log10()))
        blob=dict(frames=frames,supervision=cpu_tree(batch['supervision']),metadata=batch['metadata'],
            reconstruction_psnr=renders,A2_source_sha256=identity['sha256'],admission=False,
            expected_prefix_gs=[16384,32768,49152,65536])
        assert [f['gs'].shape[1] for f in frames]==[16384]*4
        atomic_save(blob,path);completed.append(str(path))
        print(json.dumps(dict(event='cache_window',rank=rank,split=split,local=local,psnr=renders)),flush=True)
    (out/f'COMPLETE_rank{rank}.json').write_text(json.dumps(dict(status='PASSED',rank=rank,windows=completed,
        seconds=time.monotonic()-start,native_first_frame_parity=provider.native_parity_verified,A2=identity),indent=2)+'\n')


if __name__=='__main__':
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    try:work(rank,world)
    except Exception:
        (ROOT/'cache'/f'FAILED_rank{rank}.json').write_text(json.dumps(dict(status='FAILED',traceback=traceback.format_exc()),indent=2)+'\n')
        raise
