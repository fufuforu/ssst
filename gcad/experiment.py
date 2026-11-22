"""Fixed-budget fresh4 B0/B1/B2 training, held-out evaluation, and reporting.

Run from sealed source: python -m gcad.experiment --run RUN --stage all
"""
from pathlib import Path
import argparse, copy, csv, gc, hashlib, json, os, sys, time, shutil
import numpy as np
import torch
from gcad.appearance import AppearanceDecoder, FrozenGeometryReconstructor, project
from gcad.data import read_context, read_supervision


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def tensor_sha(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)


def csvwrite(p,rows):
    if not rows:return
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)


def move(x,device):return {k:v.to(device) for k,v in x.items()}


def setup(run):
    cfg=json.loads((run/'configuration.json').read_text())
    for relative,h in json.loads((run/'SOURCE_MANIFEST.json').read_text()).items():
        assert sha(run/relative)==h,relative
    for path,h in cfg['pins'].items():assert sha(path)==h,path
    sys.path.insert(0,str(run/'model_code'))
    from scripts.gs_quality_runtime import prepare_pinned_runtime
    runtime=prepare_pinned_runtime(run/'model_code')
    from native_scannet.core import build_model,options
    from native_scannet.anchor_geometry import install
    from tokengs.options import config_defaults
    from tokengs.rendering.sh1 import SH1Renderer
    torch.set_num_threads(6);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    native=build_model(options().evolve(num_gs_tokens=1024,num_input_views=2))
    install(native,config_defaults['train_siu3r_unified_query_v1'],False)
    saved=torch.load(cfg['checkpoint'],map_location='cpu',mmap=True,weights_only=False)
    assert saved['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    native.load_state_dict({k.removeprefix('core.reconstruction.'):v for k,v in saved['model'].items() if k.startswith('core.reconstruction.')},strict=True)
    del saved
    renderer=SH1Renderer(config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=6,znear=.015,zfar=15.,deferred_bp=False))
    write(run/'IDENTITY.json',dict(job=os.environ.get('SLURM_JOB_ID'),gpu=torch.cuda.get_device_name(),runtime=runtime,git_commit=cfg['git_commit']))
    return cfg,native,renderer


def cache(run,cfg,native):
    from native_scannet.core import model_input
    from native_scannet.anchor_geometry import make_seed
    from tokengs.models.instok_metric_omega import FrozenMetricOmega
    from tokengs.models.qp_anchor_joint4 import native_row
    from scripts.unposed_gt_protocol import context_geometry
    from scripts.instok_numeric_stability import renderable_context_geometry
    wrapper=FrozenGeometryReconstructor(native.cuda(),'original').eval()
    appearance_ids={id(p) for p in wrapper.appearance.parameters()}
    frozen={n:tensor_sha(p) for n,p in native.named_parameters() if id(p) not in appearance_ids}
    write(run/'FROZEN_PARAMETERS.json',frozen)
    omega=FrozenMetricOmega(json.loads((run/'base4_configuration.json').read_text())).cuda().eval().requires_grad_(False)
    (run/'cache').mkdir(exist_ok=True);timing=[]
    for rec in cfg['train']+cfg['evaluation']:
        name=rec['name'];inp=move(read_context(cfg['data_root'],rec),'cuda')
        torch.cuda.synchronize();tick=time.perf_counter()
        with torch.no_grad():
            omega.context_K=inp['intrinsics']
            try:raw=context_geometry(omega(inp['rgb']),inp['intrinsics'])
            finally:omega.context_K=None
            geo,_=renderable_context_geometry(raw);seed=make_seed(geo,inp['rgb']);row=native_row(geo,inp['rgb'])
            native.anchor_seed=seed;native.vggt_encoder.row=row
            ctx=wrapper.extract(model_input(row))
            torch.cuda.synchronize();frontend_seconds=time.perf_counter()-tick
            reconstructed=wrapper.appearance(ctx)
            torch.cuda.synchronize();single_pass_seconds=time.perf_counter()-tick
            original=native.forward_gaussians(model_input(row))
            torch.testing.assert_close(original,reconstructed,rtol=0,atol=0)
            assert original.shape==(1,65536,23)
            if rec['cohort']=='legacy8':
                ref=torch.load(Path(cfg['legacy_inputs'])/name/'context_loss.pt',map_location='cpu',weights_only=False)
                from tokengs.models.qp_anchor_joint4 import scale_gaussians
                assert torch.equal(scale_gaussians(original.float(),.25).cpu(),ref['gaussians']), 'fresh4 historical parity'
        torch.cuda.synchronize();elapsed=time.perf_counter()-tick
        payload=move(ctx,'cpu');torch.save(payload,run/'cache'/f'{name}.pt')
        write(run/'cache'/f'{name}.json',dict(geometry_sha=tensor_sha(ctx['partial']),cameras_sha=tensor_sha(ctx['cameras']),anchors_sha=tensor_sha(ctx['anchors']),
                    initial_native_GS_parity=True,cache_sha256=sha(run/'cache'/f'{name}.pt')))
        timing.append(dict(window=name,frontend_seconds=frontend_seconds,single_pass_original_seconds=single_pass_seconds,
                           total_with_parity_seconds=elapsed,measurement='one cold/full frontend per window, no renderer or disk reads'))
        native.anchor_seed=None;native.anchor_final=None;native.anchor_reads={};native.vggt_encoder.row=None;wrapper.captured.clear()
        del inp,raw,geo,seed,row,ctx,original,reconstructed,payload
        gc.collect();torch.cuda.empty_cache();print('cached',name,flush=True)
    assert frozen=={n:tensor_sha(p) for n,p in native.named_parameters() if id(p) not in appearance_ids}
    native.cpu();omega.cpu();del omega
    for handle in wrapper.handles:handle.remove()
    del wrapper;gc.collect();torch.cuda.empty_cache()
    write(run/'CACHE_COMPLETE.json',dict(status='PASSED',windows=len(timing),frozen_hashes_verified=True,initial_native_GS_bitwise_parity=True,timing=timing))


def load_context(run,rec,device='cuda'):
    path=run/'cache'/f'{rec["name"]}.pt'
    receipt=json.loads(path.with_suffix('.json').read_text())
    assert sha(path)==receipt['cache_sha256']
    context=torch.load(path,map_location=device,weights_only=True)
    assert tensor_sha(context['partial'])==receipt['geometry_sha']
    return context


def render(renderer,gs,supervision):
    from tokengs.models.qp_anchor_joint4 import scale_gaussians
    return renderer.render(scale_gaussians(gs.float(),.25),supervision['cameras'],gs.new_zeros(3),supervision['intrinsics'])


def projection_check(ctx):
    """Compare center projection against the actual pinned gsplat CUDA kernel."""
    from gsplat.cuda._wrapper import fully_fused_projection
    partial=ctx['partial'].float();k=ctx['intrinsics'].float();km=k.new_zeros((*k.shape[:2],3,3))
    km[...,0,0]=k[...,0];km[...,1,1]=k[...,1];km[...,0,2]=k[...,2];km[...,1,2]=k[...,3];km[...,2,2]=1
    radii,means,depths,conics,comp=fully_fused_projection(partial[0,:,:3],None,partial[0,:,6:10],partial[0,:,3:6],
          ctx['cameras'][0].transpose(-1,-2).float(),km[0],256,256,near_plane=.06,far_plane=60.,packed=False)
    grid,valid=project(partial[...,:3],ctx['cameras'],k,(256,256))
    pixels=(grid+1)*128
    raster_valid=(radii>0).all(-1) if radii.ndim==3 else radii>0
    mask=valid[0]&raster_valid
    assert mask.any()
    error=float((pixels[0][mask]-means[mask]).abs().max())
    assert error<2e-3,error
    return dict(max_pixel_error=error,count=int(mask.sum()),renderer_lowpass='unchanged; center projection does not use covariance')


def evaluate(run,cfg,model,renderer,perceptual,arm):
    from native_scannet.core import ssim_loss
    from skimage.metrics import structural_similarity
    rows=[];times=[];outdir=run/'predictions'/arm;outdir.mkdir(parents=True)
    model.eval()
    for rec in cfg['evaluation']:
        ctx=load_context(run,rec)
        # Model must finish before evaluation Novel RGB/depth is opened.
        with torch.no_grad():
            for _ in range(2):gs=model(ctx)
            torch.cuda.synchronize();tick=time.perf_counter()
            for _ in range(5):gs=model(ctx)
            torch.cuda.synchronize();times.append((time.perf_counter()-tick)/5)
        supervision=move(read_supervision(cfg['data_root'],rec,True),'cuda')
        with torch.no_grad():
            torch.cuda.synchronize();tick=time.perf_counter();output=render(renderer,gs,supervision);torch.cuda.synchronize();render_seconds=time.perf_counter()-tick
            pred=output['images_pred'].clamp(0,1);truth=supervision['rgb'];depth=output['depths_pred']/.15
            lp=perceptual(pred.flatten(0,1)*2-1,truth.flatten(0,1)*2-1).flatten()
            for v in range(pred.shape[1]):
                p,t=pred[0,v],truth[0,v];delta=(p-t)
                d=supervision['depth_m'][0,v];valid=torch.isfinite(d)&(d>0)&torch.isfinite(depth[0,v])
                ssim=structural_similarity(p.cpu().numpy().transpose(1,2,0),t.cpu().numpy().transpose(1,2,0),data_range=1.,channel_axis=2)
                rows.append(dict(arm=arm,cohort=rec['cohort'],window=rec['name'],room=rec['scene'].split('_')[0],view=v,split='context' if v<2 else 'novel',
                    psnr=float(-10*delta.square().mean().clamp_min(1e-12).log10()),ssim=float(ssim),lpips=float(lp[v]),l1=float(delta.abs().mean()),
                    depth_mae_m=float((depth[0,v]-d).abs()[valid].mean()) if valid.any() else None,depth_valid_pixels=int(valid.sum()),render_seconds=render_seconds))
            np.savez_compressed(outdir/f'{rec["name"]}.npz',rgb=pred[0].cpu().numpy(),depth_m=depth[0,:,0].cpu().numpy(),gt=truth[0].cpu().numpy())
        del ctx,supervision,gs,output,pred,truth,depth
    return rows,dict(arm=arm,appearance_inference_seconds=float(np.median(times)),inference_scope='cached frozen geometry to GS; renderer separately per view rows')


def train(run,cfg,native,renderer):
    from native_scannet.core import ssim_loss
    import lpips
    perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
    initial=AppearanceDecoder(native,'original').state_dict()
    initial={k:v.detach().cpu().clone() for k,v in initial.items()}
    allrows=[];curves=[];efficiency=[];validation={}
    for arm,mode in [('B0','original'),('B1','parent_projected'),('B2','child_center')]:
        torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
        model=AppearanceDecoder(native,mode,cfg['rank']).cuda().train()
        missing=model.load_state_dict(initial,strict=False)
        assert not missing.unexpected_keys and all(n.startswith('adapter.') for n in missing.missing_keys)
        groups=[]
        for wd in (0.,.05):
            params=[p for n,p in model.named_parameters() if (0. if p.ndim<2 else .05)==wd]
            groups.append(dict(params=params,weight_decay=wd))
        optimizer=torch.optim.AdamW(groups,lr=cfg['lr'],betas=(.9,.95),eps=1e-8,foreach=False)
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter();grad_checks=[]
        ctx=load_context(run,cfg['train'][0]);projection=projection_check(ctx)
        # Exact disabled/new-branch equivalence before every arm's first update.
        with torch.no_grad():
            original_mode,adapter=model.mode,model.adapter
            model.adapter=None;baseline=model(ctx);model.adapter=adapter;model.mode=original_mode
            assert torch.equal(baseline,model(ctx)), 'zero initialization not identity'
        del ctx,baseline
        log=(run/'LOGS'/f'{arm}.jsonl').open('x')
        for step in range(cfg['steps']):
            rec=cfg['train'][cfg['order'][step]];ctx=load_context(run,rec)
            # Training targets permitted only for the training manifest.
            supervision=move(read_supervision(cfg['data_root'],rec,False),'cuda')
            assert 'depth_m' not in supervision
            optimizer.zero_grad(set_to_none=True)
            warm=cfg['warmup'];phase=max(0.,(step-warm)/max(1,cfg['steps']-warm))
            lr=cfg['lr']*(min(1.,(step+1)/warm) if step<warm else .1+.9*.5*(1+np.cos(np.pi*phase)))
            for group in optimizer.param_groups:group['lr']=lr
            torch.cuda.synchronize();tick=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16):gs=model(ctx)
            assert torch.equal(gs[...,:3],ctx['partial'][...,:3]) and torch.equal(gs[...,4:11],ctx['partial'][...,3:]), 'geometry changed'
            output=render(renderer,gs,supervision);pred=output['images_pred'].clamp(0,1);gt=supervision['rgb']
            flat,truth=pred.flatten(0,1),gt.flatten(0,1)
            l1=(pred-gt).abs().mean();ssim=ssim_loss(flat,truth)
            lp=perceptual(flat.float()*2-1,truth.float()*2-1).mean()
            loss=l1+.2*ssim+.05*lp
            assert torch.isfinite(loss);loss.backward()
            checks={n:float(p.grad.float().norm()) if p.grad is not None else 0. for n,p in model.named_parameters()
                    if n.startswith('adapter.') or n=='post_rgb_delta_head.weight'}
            assert checks['post_rgb_delta_head.weight']>0
            if model.adapter is not None:
                assert checks['adapter.out.weight']>0
                if step>=2:assert checks['adapter.reduce.weight']>0 and checks['adapter.hidden.1.weight']>0
            if step in (0,1,cfg['steps']-1):grad_checks.append(dict(step=step+1,norms=checks))
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            torch.cuda.synchronize();seconds=time.perf_counter()-tick
            entry=dict(arm=arm,step=step+1,window=rec['name'],lr=float(lr),loss=float(loss.detach()),l1=float(l1.detach()),ssim_loss=float(ssim.detach()),lpips=float(lp.detach()),
                seconds=seconds,gradient_norm=float(norm),peak_bytes=torch.cuda.max_memory_allocated())
            if model.adapter is not None:entry.update({k:float(v) for k,v in model.adapter.last_stats.items()})
            curves.append(entry);log.write(json.dumps(entry)+'\n');log.flush()
            if step%10==0:print(entry,flush=True)
            del ctx,supervision,gs,output,pred,gt,flat,truth,l1,ssim,lp,loss
        log.close();seconds=time.perf_counter()-start
        checkpoint=run/'CHECKPOINTS'/f'{arm}.pt'
        torch.save(dict(appearance={k:v.detach().cpu() for k,v in model.state_dict().items()},mode=mode,steps=cfg['steps'],configuration=cfg,optimizer=optimizer.state_dict(),rng=torch.get_rng_state()),checkpoint)
        frozen=json.loads((run/'FROZEN_PARAMETERS.json').read_text())
        assert all(tensor_sha(dict(native.named_parameters())[n])==h for n,h in frozen.items())
        rows,inf=evaluate(run,cfg,model,renderer,perceptual,arm);allrows+=rows
        inf.update(parameters=sum(p.numel() for p in model.parameters()),adapter_parameters=sum(p.numel() for p in model.adapter.parameters()) if model.adapter else 0,
            train_seconds=seconds,peak_train_bytes=max(r['peak_bytes'] for r in curves if r['arm']==arm),checkpoint_sha256=sha(checkpoint))
        efficiency.append(inf);validation[arm]=dict(geometry_preserved_every_update=True,frozen_parameter_hashes_equal=True,initialization_exact=True,projection=projection,gradient_checks=grad_checks,steps=cfg['steps'])
        write(run/'VALIDATION.json',validation);csvwrite(run/'TRAINING_CURVES.csv',curves);csvwrite(run/'PER_VIEW_RESULTS.csv',allrows);csvwrite(run/'EFFICIENCY_COMPARISON.csv',efficiency)
        model.cpu();del model,optimizer;gc.collect();torch.cuda.empty_cache()
    summarize(run,cfg,allrows,curves,efficiency)
    write(run/'COMPLETE.json',dict(status='PASSED',arms=['B0','B1','B2'],steps_each=cfg['steps'],evaluation_windows=len(cfg['evaluation']),
           files={p.name:sha(p) for p in run.glob('*.csv')}))
    destination=Path(cfg['report_directory'])
    for pattern in ('*.csv','REPORT_ZH.md','VALIDATION.json','DECISION.json','COMPLETE.json'):
        for path in run.glob(pattern):shutil.copy2(path,destination/path.name)
    for path in (run/'FIGURES').iterdir():shutil.copy2(path,destination/'FIGURES'/path.name)
    for path in (run/'CHECKPOINTS').iterdir():
        target=destination/'CHECKPOINTS'/path.name
        assert not target.exists();target.symlink_to(path)
    shutil.copy2(run/'IDENTITY.json',destination/'LOGS/IDENTITY.json')


def summarize(run,cfg,rows,curves,efficiency):
    from gcad.figures import figures
    metrics=['psnr','ssim','lpips','l1','depth_mae_m']
    window=[];room=[];comparison=[]
    for arm in ('B0','B1','B2'):
        for rec in cfg['evaluation']:
            for split in ('novel','context'):
                rr=[r for r in rows if r['arm']==arm and r['window']==rec['name'] and r['split']==split]
                window.append(dict(arm=arm,cohort=rec['cohort'],window=rec['name'],room=rec['scene'].split('_')[0],split=split,**{k:float(np.mean([r[k] for r in rr if r[k] is not None])) for k in metrics}))
        for cohort in ('legacy8','independent8'):
            for rm in sorted({r['room'] for r in window if r['cohort']==cohort}):
                for split in ('novel','context'):
                    rr=[r for r in window if r['arm']==arm and r['cohort']==cohort and r['room']==rm and r['split']==split]
                    room.append(dict(arm=arm,cohort=cohort,room=rm,split=split,**{k:float(np.mean([r[k] for r in rr])) for k in metrics}))
            rr=[r for r in room if r['arm']==arm and r['cohort']==cohort and r['split']=='novel']
            cr=[r for r in room if r['arm']==arm and r['cohort']==cohort and r['split']=='context']
            comparison.append(dict(arm=arm,cohort=cohort,**{k:float(np.mean([r[k] for r in rr])) for k in metrics},context_psnr=float(np.mean([r['psnr'] for r in cr]))))
    csvwrite(run/'PER_WINDOW_RESULTS.csv',window);csvwrite(run/'PER_ROOM_RESULTS.csv',room);csvwrite(run/'MODEL_COMPARISON.csv',comparison)
    differences={}
    for control in ('B0','B1'):
        vals=[]
        for rm in sorted({r['room'] for r in room if r['cohort']=='independent8'}):
            def row(arm):return next(r for r in room if r['room']==rm and r['arm']==arm and r['cohort']=='independent8' and r['split']=='novel')
            vals.append(row('B2')['psnr']-row(control)['psnr'])
        a=np.array(vals);rng=np.random.default_rng(cfg['seed']);bs=a[rng.integers(0,len(a),(2000,len(a)))].mean(1)
        differences[control]=dict(delta_psnr=float(a.mean()),room_CI95=np.quantile(bs,[.025,.975]).tolist(),improved_rooms=int((a>0).sum()),rooms=len(a))
        differences[control]['other_metrics']={}
        for metric in ('ssim','lpips','l1','depth_mae_m'):
            values=[]
            for rm in sorted({r['room'] for r in room if r['cohort']=='independent8'}):
                left=next(r for r in room if r['room']==rm and r['arm']=='B2' and r['cohort']=='independent8' and r['split']=='novel')
                right=next(r for r in room if r['room']==rm and r['arm']==control and r['cohort']=='independent8' and r['split']=='novel')
                values.append(left[metric]-right[metric])
            data=np.array(values);boot=data[rng.integers(0,len(data),(2000,len(data)))].mean(1)
            differences[control]['other_metrics'][metric]=dict(delta=float(data.mean()),room_CI95=np.quantile(boot,[.025,.975]).tolist())
    b2=next(r for r in comparison if r['arm']=='B2' and r['cohort']=='independent8')
    controls=[r for r in comparison if r['arm'] in ('B0','B1') and r['cohort']=='independent8']
    signal=all(differences[a]['delta_psnr']>=.3 and differences[a]['room_CI95'][0]>0 and differences[a]['improved_rooms']>=6 for a in ('B0','B1'))
    signal=signal and all(b2['ssim']>=r['ssim']-.005 and b2['lpips']<=r['lpips']+.01 and b2['depth_mae_m']<=r['depth_mae_m']+.01 for r in controls)
    write(run/'DECISION.json',dict(signal_for_followup=signal,paired= differences,single_seed=True,automatic_extra_training=False,
        recommendation='有继续研究信号，先补配对种子验证；不自动进入完整训练' if signal else '此固定短预算未达到继续投入门槛，停止追加训练；不等同于所有训练预算下无效'))
    figures(run,cfg,window,curves)
    lines=['# GCAD 第一轮真实结果','',f"每组 {cfg['steps']} updates，seed {cfg['seed']}，训练16场景16窗口；独立8物理房间16窗口和历史8房间16窗口。",
           '几何/相机/Anchor冻结，65536 GS，SH1；RGB L1 + .2 SSIM loss + .05 LPIPS。单种子、小训练集，不能当作完整训练最终结论。','',
           '|arm|cohort|Novel PSNR|SSIM|LPIPS|L1|Depth MAE(m)|Context PSNR|','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in comparison:lines.append('|'+r['arm']+'|'+r['cohort']+'|'+ '|'.join(f'{r[k]:.6f}' for k in metrics+['context_psnr'])+'|')
    lines+=['',json.dumps(differences,ensure_ascii=False),'',('存在值得补种子验证的正面信号。' if signal else '未达到预设继续投入门槛，当前不建议完整端到端训练。'),
             'Depth图可因Opacity训练而变化，即使XYZ/scale/rotation逐位固定。推理成本表只计缓存几何后的外观解码；完整在线特征抽取时间另见CACHE_COMPLETE，含逐窗口单次在线原模型前向和额外parity的分离计时；新模型完整稳定端到端时延尚需专测。']
    (run/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--stage',choices=['all'],default='all');args=p.parse_args()
    run=args.run.resolve();assert not (run/'IDENTITY.json').exists(),'fresh job only; never silently overwrite outputs'
    cfg,native,renderer=setup(run)
    cache(run,cfg,native);train(run,cfg,native,renderer)

if __name__=='__main__':main()
