"""Real-data full-width GPU gate. Never marks CPU fixtures as production validation."""
import argparse,json,time,traceback
from pathlib import Path
import torch
from .config import Config
from .factory import build
from .data import Dataset,move_batch
from .losses import sequence_loss
from .training import parameter_groups


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--worst-case',action='store_true');p.add_argument('--output',type=Path)
    p.add_argument('--sample-index',type=int,default=0);a=p.parse_args()
    root=a.root;c=Config(**json.loads((root/'config.json').read_text()))
    directory=a.output or root/('preflight_worst_case' if a.worst_case else 'preflight')
    directory.mkdir(parents=True,exist_ok=False)
    torch.cuda.set_device(0);start=time.perf_counter()
    hardware=dict(name=torch.cuda.get_device_name(0),total_memory=torch.cuda.get_device_properties(0).total_memory,
                  node=__import__('socket').gethostname())
    (directory/'STARTED.json').write_text(json.dumps(dict(hardware=hardware,worst_case=a.worst_case),indent=2)+'\n')
    try:
        model=build(c,'cuda',directory/'INITIALIZATION.json')
        if a.worst_case:
            actual=model.admission
            def force(*args,**kwargs):
                keep,stats=actual(*args,**kwargs)
                return torch.ones_like(keep),stats
            model.admission=force
        data=Dataset(root/'sequence_manifest.json','train',root/'data_cache',c)
        batch=move_batch(data[a.sample_index],'cuda')
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
        model.train();torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            outputs,state=model(batch['inputs']['images'][None],batch['inputs']['intrinsics'][None],update=101)
        assert outputs[0]['num_tokens']==c.tokens_per_frame and outputs[0]['num_gaussians']==c.tokens_per_frame*c.children
        if a.worst_case:
            assert state.parent_ids.numel()==len(outputs)*c.tokens_per_frame
            assert outputs[-1]['num_gaussians']==len(outputs)*c.tokens_per_frame*c.children
        first=outputs[0]['candidate_spatial'].latent_tokens;first.retain_grad()
        candidates=[out['candidate_spatial'].latent_tokens for out in outputs]
        for tensor in candidates:tensor.retain_grad()
        budget=((len(data)+c.global_batch-1)//c.global_batch)*c.epochs
        loss,metrics=sequence_loss(model,outputs,batch,perceptual,101,budget,diagnostic=True)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite preflight loss')
        loss.backward()
        families=('decoder.blocks','decoder.color_blocks','decoder.non_rgb','decoder.color_head','recurrent','camera_head','depth_adapter',
                  'understanding.detection','understanding.affinity','understanding.fusion','understanding.semantic_update')
        gradients={name:sum(float(p.grad.float().square().sum()) for p in model.get_submodule(name).parameters() if p.grad is not None)**.5 for name in families}
        bootstrap_pairs=sum(value for key,value in metrics.items() if key.startswith('bootstrap/step') and key.endswith('/positive_pairs'))
        (directory/'BOOTSTRAP_AUDIT.json').write_text(json.dumps(dict(positive_pairs=bootstrap_pairs,
                 labels={key:value for key,value in metrics.items() if key.startswith('bootstrap/')},
                 fusion_gradient=gradients['understanding.fusion']),indent=2)+'\n')
        if c.bootstrap_fusion_weight>0:
            assert bootstrap_pairs>0,'No reliable cross-frame bootstrap pairs in real-data preflight'
            assert gradients['understanding.fusion']>0,'Bootstrap pairs did not reach Fusion gradients'
        (directory/'GRADIENT_AUDIT.json').write_text(json.dumps(dict(gradients=gradients,
             frames=[dict(step=i+1,tokens=o['num_tokens'],matched=int((o['matching']['kind']==0).sum()),
                          births=int((o['matching']['kind']==1).sum())) for i,o in enumerate(outputs)]),indent=2)+'\n')
        required=['decoder.blocks','decoder.color_blocks','decoder.non_rgb','decoder.color_head','recurrent','camera_head','depth_adapter','understanding.detection']
        assert all(gradients[name]>0 for name in required),gradients
        assert first.grad is not None and first.grad.abs().sum()>0
        rejected=[]
        for out,tensor in zip(outputs,candidates):
            mask=~out['accepted']
            if mask.any():
                assert tensor.grad is not None and tensor.grad[:,mask].abs().sum()>0
                rejected.append(float(tensor.grad[:,mask].abs().sum()))
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        # Full AdamW would be sharded during actual four-rank training. This gate
        # measures the forward/backward graph; optimizer memory is tested by the
        # short four-rank run, rather than hiding it with an unrepresentative SGD.
        distributions={}
        for t,out in enumerate(outputs):
            values=dict(distance=out['admission'].get('distance'),scale=out['solo']['gaussians'][...,4:7],
                        opacity=out['solo']['gaussians'][...,3],contribution=out['candidate_mass'],
                        association=out['solo']['membership'])
            distributions[f'step{t+1}']={name:torch.quantile(value.detach().float().flatten(),torch.tensor([0.,.1,.5,.9,.99,1.],device=value.device)).cpu().tolist()
                          for name,value in values.items() if value is not None and value.numel()}
        receipt=dict(status='PASSED',hardware=hardware,full_width=True,worst_case=a.worst_case,distributions=distributions,
                     counts=[dict(tokens=o['num_tokens'],gaussians=o['num_gaussians']) for o in outputs],
                     gradients=gradients,rejected_candidate_gradient_norms=rejected,
                     loss=float(loss),metrics=metrics,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                     seconds=time.perf_counter()-start,metadata=batch['metadata'])
        # Exercise actual metric imports, image logging and event files before
        # formal training can reach its first validation interval.
        model.zero_grad(set_to_none=True)
        del loss,outputs,state,batch,candidates,first,out,tensor
        import gc
        gc.collect()
        from torch.utils.tensorboard import SummaryWriter
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from .evaluate import evaluate
        val=Dataset(root/'sequence_manifest.json','val',root/'data_cache',c)
        event_dir=root/'tensorboard'/directory.name
        with SummaryWriter(str(event_dir)) as writer:
            evaluate(model,val,perceptual,writer,0,directory/'METRICS_SMOKE.json',limit=1,prefix='val_smoke')
        events=EventAccumulator(str(event_dir));events.Reload()
        if 'val_smoke/step1/context/psnr' not in events.Tags()['scalars']:
            raise RuntimeError('Real TensorBoard metric event smoke failed')
        receipt['metric_and_tensorboard_smoke']='PASSED'
        receipt['peak_gpu_bytes']=torch.cuda.max_memory_allocated()
        receipt['seconds']=time.perf_counter()-start
        (directory/'COMPLETE.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        print(json.dumps(receipt,indent=2),flush=True)
    except Exception:
        (directory/'FAILED.json').write_text(json.dumps(dict(status='FAILED',hardware=hardware,
                          cuda_out_of_memory=isinstance(__import__('sys').exc_info()[1],torch.OutOfMemoryError),traceback=traceback.format_exc(),
                          gpu_peak=torch.cuda.max_memory_allocated()),indent=2))
        raise


if __name__=='__main__':main()
