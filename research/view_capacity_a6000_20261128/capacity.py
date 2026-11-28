"""Isolated real-data single-GPU train/inference capacity measurements."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path


def write(path,value):
    p=Path(path);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def dynamic_scopes(step,eligible):
    n=len(eligible)+1
    result={'current':[step]}
    if step:result['history']=list(range(step))
    novel=[n+i for i in range(step) if bool(eligible[i])]
    if novel:result['novel']=novel
    return result


def batch(root,scene_index,n,device,training=True):
    import numpy as np
    import torch
    from streaming_v1.data import read_rgb,read_labels
    seq=json.loads((root/'sequences.json').read_text())[scene_index]
    scene=Path(seq['scene_root']);frames=seq['frames'][:2*n-1]
    if len(frames)<2*n-1:raise ValueError('Insufficient validated real frames')
    ids=frames[::2]+frames[1::2]
    rgb=read_rgb(scene,ids);sem,inst,depth=read_labels(scene,ids)
    cameras=torch.stack([torch.from_numpy(np.loadtxt(scene/'extrinsic'/f'{f}.txt').astype(np.float32)) for f in ids])
    cameras=torch.linalg.inv(cameras[:1])@cameras;cameras[:,:3,3]*=.15
    m=np.loadtxt(scene/'intrinsic.txt').astype(np.float32)
    k=torch.tensor([m[0,0],m[1,1],m[0,2],m[1,2]]).repeat(len(ids),1)
    if not training:
        return dict(inputs=dict(images=rgb[:n],intrinsics=k[:n])),seq
    from b2.data import target_overlap
    # Coverage is only a supervision selector, never an encoder input.
    cam_metric=cameras.clone();cam_metric[:,:3,3]/=.15
    eligible=torch.tensor([target_overlap(depth,cam_metric,k,n+i,range(i+2),.1)>=.3 for i in range(n-1)])
    return dict(inputs=dict(images=rgb[:n].to(device),intrinsics=k[:n].to(device)),
        supervision={name:x.to(device) for name,x in dict(rgb=rgb,semantic=sem,instance=inst,
            depth_m=depth,c2w=cameras,intrinsics=k,novel_eligible=eligible).items()}),seq


def worker(a):
    import torch
    from b2.source_location import install
    install()
    from b2.config import Config
    from b2.factory import build
    from b2.training import parameter_groups
    import b2.losses as losses
    losses.scopes=dynamic_scopes
    root=a.root;out=root/'results'/f'{a.mode}_scene{a.scene}_views{a.views}.json'
    started=time.monotonic();phase='model_initialization'
    record=dict(mode=a.mode,scene_index=a.scene,views=a.views,device=torch.cuda.get_device_name(0),
        total_gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
        status='STARTED',training_protocol='single GPU full AdamW, batch1, full BPTT, two updates',
        model_initialization='fresh task heads; pretrained frozen Omega/SAM; no trained checkpoint')
    write(out,record)
    try:
        c=Config(**json.loads((root/'config.json').read_text()))
        model=build(c,'cuda');data,seq=batch(root,a.scene,a.views,'cuda',training=a.mode=='train')
        record.update(scene=seq['scene'],context_frames=seq['frames'][:2*a.views-1:2],
                      novel_supervised=int(data['supervision']['novel_eligible'].sum()) if a.mode=='train' else None)
        torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        if a.mode=='train':
            import lpips
            perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
            groups,_=parameter_groups(model,c)
            optimizer=torch.optim.AdamW(groups,lr=c.learning_rate,betas=(.9,.95),eps=1e-8)
            model.train();iterations=[]
            for iteration in range(2):
                optimizer.zero_grad(set_to_none=True);phase='model_forward'
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    outputs,state=model(data['inputs']['images'][None],data['inputs']['intrinsics'][None],update=2000)
                phase='loss_forward'
                # Mature schedule includes LPIPS, understanding and auxiliary
                # branch (rather than a deceptively cheap zero-LPIPS first step).
                loss,metrics=losses.sequence_loss(model,outputs,data,perceptual,2000,4060,False,bootstrap_total=20000)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                phase='backward';loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                record['forward_backward_verified']=True
                phase='optimizer_step';optimizer.step();torch.cuda.synchronize()
                iterations.append(dict(loss=float(loss.detach()),tokens=outputs[-1]['num_tokens'],
                    gaussians=outputs[-1]['num_gaussians'],peak_bytes=torch.cuda.max_memory_allocated()))
                del outputs,state,loss
            record['iterations']=iterations;record['optimizer_updates']=2
        else:
            model.eval();state=None;steps=[]
            # The frozen semantic lift uses an internal rasterizer adjoint
            # under enable_grad. no_grad permits that local computation;
            # inference_mode prevents it and is incompatible with this operator.
            with torch.no_grad():
                for t in range(a.views):
                    phase=f'inference_frame_{t+1}'
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        output,state=model.step(data['inputs']['images'][t:t+1].cuda(),data['inputs']['intrinsics'][t:t+1].cuda(),state,2000)
                    rendered=model.render(output['full'],output['full']['c2w'][:,None],output['full']['intrinsics'][:,None])
                    torch.cuda.synchronize()
                    steps.append(dict(frame=t+1,tokens=output['num_tokens'],gaussians=output['num_gaussians'],
                                      allocated_bytes=torch.cuda.memory_allocated(),peak_bytes=torch.cuda.max_memory_allocated()))
                    del rendered,output
            record['steps']=steps
        record.update(status='PASSED',compute_seconds=time.monotonic()-start)
    except Exception as error:
        record.update(status='OOM' if isinstance(error,torch.OutOfMemoryError) else 'ERROR',
                      failed_phase=phase,traceback=traceback.format_exc())
    record.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-started)
    write(out,record);print(json.dumps({k:v for k,v in record.items() if k not in ['steps','traceback']},indent=2),flush=True)
    return 0 if record['status'] in ['PASSED','OOM'] else 2


def run(a):
    root=a.root;(root/'results').mkdir(exist_ok=True)
    summary=json.loads((root/'SUMMARY.json').read_text()) if (root/'SUMMARY.json').exists() else dict(status='RUNNING',limits=dict(train=32,infer=256),protocol='two real scenes; predicted admission; single A6000')
    for mode,ceiling in [('train',32),('infer',256)]:
        if a.infer_only and mode=='train':continue
        rows=[]
        for scene in range(2):
            good=0;bad=None
            def test(n):
                command=[sys.executable,str(root/'capacity.py'),'--worker','--root',str(root),
                         '--mode',mode,'--scene',str(scene),'--views',str(n)]
                p=subprocess.run(command,cwd=root,timeout=5400)
                result=json.loads((root/'results'/f'{mode}_scene{scene}_views{n}.json').read_text())
                if result['status']=='ERROR' or p.returncode:raise RuntimeError('Capacity test implementation/data error; inspect receipt')
                return result['status']=='PASSED'
            for n in [1,2,4,8,16,32,64,128,256]:
                if n>ceiling:break
                if test(n):good=n
                else:bad=n;break
            if bad is not None:
                while bad-good>1:
                    n=(good+bad)//2
                    if test(n):good=n
                    else:bad=n
            rows.append(dict(scene=scene,max_passed_views=good,first_failed_views=bad,
                             bounded_by_test_ceiling=bad is None))
            summary[mode]=rows;write(root/'SUMMARY.json',summary)
    summary['status']='COMPLETED';write(root/'SUMMARY.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--worker',action='store_true')
    p.add_argument('--mode',choices=['train','infer']);p.add_argument('--scene',type=int);p.add_argument('--views',type=int)
    p.add_argument('--infer-only',action='store_true')
    args=p.parse_args();raise SystemExit(worker(args) if args.worker else run(args))
