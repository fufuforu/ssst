"""Sealed RGB-only matched continuation with live geometry and appearance decoders."""
from pathlib import Path
from types import SimpleNamespace
import argparse, gc, json, math, os, shutil, time
import numpy as np
import torch
from gcad.experiment import sha, write, csvwrite, move, render, setup
from gcad.data import read_context, read_supervision
from structexp.support import install


def configure_trainable(model):
    model.requires_grad_(False)
    for name in ('anchor_content','anchor_visual','non_rgb_activation_head',
                 'post_rgb_decoder_blocks','post_rgb_delta_head'):
        getattr(model, name).requires_grad_(True)
    model.enc_dec_backbone.decoder_blocks.requires_grad_(True)
    model.gs_tokens.requires_grad_(True)
    model.post_rgb_gs_tokens.requires_grad_(True)
    if hasattr(model, 'child_support'): model.child_support.requires_grad_(True)


def load_cache(run, rec):
    obj = torch.load(run/'cache'/f'{rec["name"]}.pt', map_location='cuda', weights_only=False)
    return obj


def forward(model, obj):
    model.anchor_seed = obj['seed']
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model.forward_decoder(SimpleNamespace(**obj['latent']))


@torch.no_grad()
def cache(run, cfg, native):
    from native_scannet.core import model_input
    from native_scannet.anchor_geometry import make_seed
    from tokengs.models.instok_metric_omega import FrozenMetricOmega
    from tokengs.models.qp_anchor_joint4 import native_row
    from scripts.unposed_gt_protocol import context_geometry
    from scripts.instok_numeric_stability import renderable_context_geometry
    native.cuda().eval().requires_grad_(False)
    omega = FrozenMetricOmega(json.loads((run/'base4_configuration.json').read_text())).cuda().eval().requires_grad_(False)
    (run/'cache').mkdir()
    maximum = 0.; timings=[]
    for rec in cfg['train']+cfg['evaluation']:
        inp = move(read_context(cfg['data_root'],rec),'cuda')
        torch.cuda.synchronize(); tick=time.perf_counter()
        omega.context_K=inp['intrinsics']
        try: raw=context_geometry(omega(inp['rgb']),inp['intrinsics'])
        finally: omega.context_K=None
        geo,_=renderable_context_geometry(raw)
        seed=make_seed(geo,inp['rgb']);row=native_row(geo,inp['rgb'])
        native.anchor_seed=seed; native.vggt_encoder.row=row
        latent=native.forward_encoder(model_input(row).encoder)
        torch.cuda.synchronize(); frontend=time.perf_counter()-tick
        tokens=native._forward_decoder_tokens(latent)
        xyz=native.non_rgb_activation_head.deconv(tokens).reshape(1,1024,64,10)[...,:3].float()
        # Training Context only determines a global finite canonical support.
        if rec['cohort']=='train': maximum=max(maximum,float(xyz.norm(dim=-1).max()))
        with torch.autocast('cuda',dtype=torch.bfloat16):base=native.forward_decoder(latent)
        def cpu(x):
            if torch.is_tensor(x): return x.detach().cpu()
            if isinstance(x,dict): return {k:cpu(v) for k,v in x.items()}
            if isinstance(x,(tuple,list)): return type(x)(cpu(v) for v in x)
            return x
        # No GT/render camera/Novel RGB, depth or geometry in model cache.
        compact={k:seed[k] for k in ('mu','radius','color','visual')}
        payload=dict(seed=compact, latent=vars(latent), initial=base,
                     cameras=row['context_cam_view'],intrinsics=row['context_intrinsics'])
        torch.save(cpu(payload),run/'cache'/f'{rec["name"]}.pt')
        timings.append(dict(window=rec['name'],frontend_seconds=frontend))
        native.anchor_seed=None;native.anchor_final=None;native.vggt_encoder.row=None
        del inp,raw,geo,seed,row,latent,tokens,xyz,base,payload
        gc.collect();torch.cuda.empty_cache()
    native.cpu();del omega;gc.collect();torch.cuda.empty_cache()
    bound=max(8.,1.25*maximum+1.)
    write(run/'CACHE_COMPLETE.json',dict(bound=bound,train_raw_max_norm=maximum,
        support_calibration='training Context only; frozen initial decoder; fixed for every arm',timing=timings))
    return bound


def objective(renderer, gs, supervision, perceptual):
    from native_scannet.core import ssim_loss
    output=render(renderer,gs,supervision)
    pred=output['images_pred'].clamp(0,1);truth=supervision['rgb']
    l1=(pred-truth).abs().mean();ssim=ssim_loss(pred.flatten(0,1),truth.flatten(0,1))
    lp=perceptual(pred.flatten(0,1).float()*2-1,truth.flatten(0,1).float()*2-1).mean()
    loss=l1+.2*ssim+.05*lp
    return loss,dict(l1=float(l1.detach()),ssim_loss=float(ssim.detach()),lpips=float(lp.detach())),output


@torch.no_grad()
def evaluate(run,cfg,model,renderer,perceptual,arm,step,save=False):
    from skimage.metrics import structural_similarity
    model.eval(); rows=[];timings=[];structure=[]
    for index,rec in enumerate(cfg['evaluation']):
        obj=load_cache(run,rec)
        # Generation precedes access to independent targets/depth.
        torch.cuda.synchronize();tick=time.perf_counter();gs=forward(model,obj)
        torch.cuda.synchronize();timings.append(time.perf_counter()-tick)
        gt=move(read_supervision(cfg['data_root'],rec,True),'cuda')
        output=render(renderer,gs,gt);pred=output['images_pred'].clamp(0,1)
        depth=output['depths_pred']/.15
        lp=perceptual(pred.flatten(0,1).float()*2-1,gt['rgb'].flatten(0,1).float()*2-1).flatten()
        for v in range(pred.shape[1]):
            p,t=pred[0,v],gt['rgb'][0,v];d=gt['depth_m'][0,v]
            valid=torch.isfinite(d)&(d>0)&torch.isfinite(depth[0,v])
            error=depth[0,v]-d
            rows.append(dict(arm=arm,step=step,room=rec['scene'].split('_')[0],window=rec['name'],view=v,
                split='context' if v<2 else 'novel',psnr=float(-10*(p-t).square().mean().clamp_min(1e-12).log10()),
                ssim=float(structural_similarity(p.cpu().numpy().transpose(1,2,0),t.cpu().numpy().transpose(1,2,0),channel_axis=2,data_range=1.)),
                lpips=float(lp[v]),depth_mae_m=float(error[valid].abs().mean()) if valid.any() else None,
                depth_rmse_m=float(error[valid].square().mean().sqrt()) if valid.any() else None))
        if save:
            out=run/'predictions'/arm;out.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(out/f'{rec["name"]}.npz',rgb=pred[0].cpu().numpy(),gt=gt['rgb'][0].cpu().numpy(),
                depth=depth[0,:,0].cpu().numpy(),gt_depth=gt['depth_m'][0,:,0].cpu().numpy())
            if arm=='B2':
                state=model.child_support.last
                r,s=state['rotation'],state['scales'];ratio=s.max(-1).values/s.min(-1).values
                assert torch.isfinite(r).all() and torch.isfinite(s).all() and (s>=.25).all() and (s<=4.).all()
                assert (torch.linalg.det(r)-1).abs().max()<1e-4
                model.child_support.enabled=False;disabled=forward(model,obj)
                disabled_output=render(renderer,disabled,gt);model.child_support.enabled=True
                usage=dict(window=rec['name'],anisotropy_mean=float(ratio.mean()),anisotropy_std=float(ratio.std()),
                    anisotropy_p95=float(torch.quantile(ratio.float(),.95)),scale_identity_rms=float((s-1).square().mean().sqrt()),
                    clip_fraction=float(state['clip_fraction']),rotation_det_min=float(torch.linalg.det(r).min()),
                    center_rms_disabled=float((gs[...,:3]-disabled[...,:3]).square().mean().sqrt()),
                    rgb_rms_disabled=float((output['images_pred']-disabled_output['images_pred']).square().mean().sqrt()))
                structure.append(usage)
                del disabled,disabled_output
            if index<3:
                payload=dict(gs=gs.cpu(),anchors=obj['seed']['mu'].cpu(),radius=obj['seed']['radius'].cpu())
                if arm=='B2':
                    state={k:v.cpu() for k,v in model.child_support.last.items()};payload['state']=state
                    payload['disabled']=usage
                torch.save(payload,out/f'{rec["name"]}_tokens.pt')
        del obj,gs,gt,output,pred,depth
    if structure:write(run/'STRUCTURE_USAGE_ALL.json',structure)
    model.train();return rows,float(np.median(timings))


def reset(native,cfg,arm,bound):
    from native_scannet.anchor_geometry import AnchoredQuerySplat
    import types
    if hasattr(native,'child_support'):del native.child_support
    native._decode_partial_gaussians_at=types.MethodType(AnchoredQuerySplat._decode_partial_gaussians_at,native)
    saved=torch.load(cfg['checkpoint'],map_location='cpu',mmap=True,weights_only=False)
    native.load_state_dict({k.removeprefix('core.reconstruction.'):v for k,v in saved['model'].items() if k.startswith('core.reconstruction.')},strict=True)
    del saved
    torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    install(native,arm,bound,cfg['rank']);configure_trainable(native)
    return native.cuda().train()


def train(run,cfg,native,renderer,bound):
    import lpips
    perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
    validation=json.loads((run/'CPU_PREFLIGHT.json').read_text())
    validation.update(GPU='IN_PROGRESS',arms={})
    curves=[];rows=[];efficiency=[]
    for arm in cfg['arms']:
        model=reset(native,cfg,arm,bound)
        trainable=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW([dict(params=[p for p in trainable if p.ndim<2],weight_decay=0.),
                                    dict(params=[p for p in trainable if p.ndim>=2],weight_decay=.05)],
                                   lr=cfg['lr'],betas=(.9,.95),eps=1e-8,foreach=False)
        # Check initial GS and rendered RGB in the same autocast mode as training.
        parity=[]
        for rec in cfg['train']+cfg['evaluation']:
            obj=load_cache(run,rec)
            with torch.no_grad():
                result=forward(model,obj)
                baseline_error=float((result-obj['initial']).abs().max())
                assert baseline_error<1e-5,baseline_error
                if arm!='B0':
                    model.child_support.enabled=False;base=forward(model,obj);model.child_support.enabled=True
                    center_error=float((base-result).abs().max());assert center_error<1e-5,center_error
                    # Predicted Context cameras only: no Novel RGB opened here.
                    gt=dict(cameras=obj['cameras'],intrinsics=obj['intrinsics'])
                    rgb_error=float((render(renderer,result,gt)['images_pred']-render(renderer,base,gt)['images_pred']).abs().max())
                    assert rgb_error<1e-4,rgb_error
                    parity.append(dict(window=rec['name'],GS_max_abs=center_error,RGB_max_abs=rgb_error,checkpoint_GS_max_abs=baseline_error))
                assert result.shape==(1,65536,23) and torch.isfinite(result).all()
            del obj,result
        initial_rows,_=evaluate(run,cfg,model,renderer,perceptual,arm,0)
        rows+=initial_rows
        grad_checks=[];stage_a=[]
        # Real single-batch RGB overfit test; these updates are discarded.
        obj=load_cache(run,cfg['train'][0]);sup=move(read_supervision(cfg['data_root'],cfg['train'][0],False),'cuda')
        assert 'depth_m' not in sup
        initial_state={k:p.detach().cpu().clone() for k,p in model.state_dict().items() if k in dict(model.named_parameters()) and dict(model.named_parameters())[k].requires_grad}
        for step in range(cfg['overfit_steps']):
            optimizer.zero_grad(set_to_none=True)
            loss,terms,_=objective(renderer,forward(model,obj),sup,perceptual)
            assert torch.isfinite(loss);loss.backward()
            if hasattr(model,'child_support'):
                head=model.child_support.net[-1]
                assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all() and head.weight.grad.norm()>0
                grad_checks.append(dict(step=step,output_row_grad=head.weight.grad.norm(dim=1).tolist(),
                    hidden_grad=float(model.child_support.net[1].weight.grad.norm())))
            torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True);optimizer.step()
            stage_a.append(float(loss.detach()))
        assert min(stage_a[1:])<stage_a[0],stage_a
        if hasattr(model,'child_support'):
            assert max(g['hidden_grad'] for g in grad_checks[2:])>0
            assert all(max(g['output_row_grad'][i] for g in grad_checks[2:])>0 for i in range(6)),grad_checks
        # Restore all trained parameters and optimizer/RNG: Stage A consumes no Stage B budget.
        state=model.state_dict()
        with torch.no_grad():
            for k,v in initial_state.items():state[k].copy_(v.to(state[k].device))
        del state,initial_state,obj,sup,optimizer,loss,_
        optimizer=torch.optim.AdamW([dict(params=[p for p in trainable if p.ndim<2],weight_decay=0.),
                                    dict(params=[p for p in trainable if p.ndim>=2],weight_decay=.05)],
                                    lr=cfg['lr'],betas=(.9,.95),eps=1e-8,foreach=False)
        torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
        validation['arms'][arm]=dict(checkpoint_strict=True,initialization=parity,overfit_loss=stage_a,gradients=grad_checks)
        write(run/'VALIDATION.json',validation)
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        with (run/'LOGS'/f'{arm}.jsonl').open('x') as log:
            for step in range(1,cfg['steps']+1):
                rec=cfg['train'][cfg['order'][step-1]]
                obj=load_cache(run,rec);sup=move(read_supervision(cfg['data_root'],rec,False),'cuda')
                assert 'depth_m' not in sup
                warm=cfg['warmup'];phase=max(0.,(step-warm)/max(1,cfg['steps']-warm))
                lr=cfg['lr']*(min(1.,step/warm) if step<=warm else .1+.9*.5*(1+math.cos(math.pi*phase)))
                for group in optimizer.param_groups:group['lr']=lr
                optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();tick=time.perf_counter()
                gs=forward(model,obj);assert torch.isfinite(gs).all()
                loss,terms,output=objective(renderer,gs,sup,perceptual)
                assert torch.isfinite(loss);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True);optimizer.step()
                torch.cuda.synchronize()
                entry=dict(arm=arm,step=step,loss=float(loss.detach()),lr=lr,seconds=time.perf_counter()-tick,gradient_norm=float(norm),**terms)
                if arm=='B2':
                    s=model.child_support.last['scales']
                    entry.update(clip_fraction=float(model.child_support.last['clip_fraction']),
                        anisotropy_mean=float((s.max(-1).values/s.min(-1).values).mean()),scale_min=float(s.min()),scale_max=float(s.max()))
                curves.append(entry);log.write(json.dumps(entry)+'\n');log.flush()
                if step%25==0:print(entry,flush=True)
                del obj,sup,gs,loss,output
                if step%cfg['eval_every']==0 or step==cfg['steps']:
                    measured,seconds=evaluate(run,cfg,model,renderer,perceptual,arm,step,step==cfg['steps']);rows+=measured
                    csvwrite(run/'PER_VIEW_RESULTS.csv',rows);csvwrite(run/'TRAINING_CURVES.csv',curves)
        checkpoint=run/'CHECKPOINTS'/f'{arm}.pt'
        torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,bound=bound,
                        configuration=cfg,steps=cfg['steps'],optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),checkpoint)
        efficiency.append(dict(arm=arm,parameters=sum(p.numel() for p in model.parameters()),
            trainable_parameters=sum(p.numel() for p in trainable),added_parameters=sum(p.numel() for p in model.child_support.parameters()) if arm!='B0' else 0,
            train_seconds=time.perf_counter()-start,cached_decoder_seconds=seconds,peak_bytes=torch.cuda.max_memory_allocated(),checkpoint_sha256=sha(checkpoint)))
        csvwrite(run/'EFFICIENCY_COMPARISON.csv',efficiency)
        model.cpu();del optimizer,trainable;gc.collect();torch.cuda.empty_cache()
    validation.update(GPU='PASSED',real_checkpoint_forward_backward='PASSED')
    write(run/'VALIDATION.json',validation)
    from structexp.report import summarize
    summarize(run,cfg,rows,curves,efficiency)
    write(run/'COMPLETE.json',dict(status='PASSED',steps_each=cfg['steps'],arms=['B0','B1','B2']))
    doc=Path(cfg['report_directory'])
    for pattern in ('*.csv','VALIDATION.json','REPORT_ZH.md','DECISION.json','COMPLETE.json','STRUCTURE_USAGE*.json','CACHE_COMPLETE.json'):
        for p in run.glob(pattern):shutil.copy2(p,doc/p.name)
    for p in (run/'FIGURES').glob('*'):shutil.copy2(p,doc/'FIGURES'/p.name)
    for p in (run/'CHECKPOINTS').glob('*'):
        (doc/'CHECKPOINTS'/p.name).symlink_to(p)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);a=p.parse_args();run=a.run.resolve()
    assert not (run/'IDENTITY.json').exists(),'new sealed run only'
    cfg,native,renderer=setup(run)
    bound=cache(run,cfg,native)
    train(run,cfg,native,renderer,bound)


if __name__=='__main__':main()
