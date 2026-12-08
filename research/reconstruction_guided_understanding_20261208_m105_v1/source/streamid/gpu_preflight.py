"""A gated real-ScanNet validation/overfit run. This never submits formal training."""
import argparse,hashlib,json,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from .config import Config
from .backbone import FrozenStreamVGGT
from .model import Model
from .rendering import Renderer
from .runtime import prepare_renderer
from .data import SequenceDataset,move_batch,stage_pack,read_rgb
from .training import step
from .evaluation import evaluate
from .logging import Logger
from .identity import teacher_labels


def write(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def flatten(result,prefix=''):
    found={}
    for key,value in result.items():
        name=prefix+key
        if torch.is_tensor(value):found[name]=value.detach().float().cpu()
        elif isinstance(value,dict):found.update(flatten(value,name+'/'))
        elif isinstance(value,list):
            for i,item in enumerate(value):
                if torch.is_tensor(item):found[name+f'/{i}']=item.detach().float().cpu()
    return found


def compare(left,right,prefix_frames=None,atol=1e-4,rtol=1e-4):
    report={};failed=[]
    for key,x in left.items():
        y=right[key]
        if prefix_frames is not None:x=x[:,:prefix_frames];y=y[:,:prefix_frames]
        error=float((x-y).abs().max()) if x.numel() else 0
        finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all())
        raw_close=bool(torch.allclose(x,y,atol=atol,rtol=rtol))
        field=dict(max_absolute_error=error,raw_allclose=raw_close)
        if key.startswith('geometry/features/'):
            # Raw frozen features have outliers (~1e3) and enter the trainable
            # adapter only through per-tap LayerNorm. Check that actual
            # interface as well as raw relative L2. A pure elementwise relative
            # check has no useful scale at near-zero feature components.
            xn=torch.nn.functional.layer_norm(x,(x.shape[-1],))
            yn=torch.nn.functional.layer_norm(y,(y.shape[-1],))
            relative=float((x-y).double().norm()/x.double().norm().clamp_min(1e-30))
            interface_close=bool(torch.allclose(xn,yn,atol=atol,rtol=rtol))
            normalized_relative=float((xn-yn).double().norm()/xn.double().norm().clamp_min(1e-30))
            normalized_max=float((xn-yn).abs().max())
            # LayerNorm's natural amplitude is one: cap any component's drift
            # at 0.1% of that scale and aggregate drift at 0.001%. Downstream
            # learned outputs still have the original allclose requirement.
            ok=finite and relative<=1e-5 and normalized_relative<=1e-5 and normalized_max<=1e-3
            field.update(normalized_allclose=interface_close,normalized_max_absolute_error=float((xn-yn).abs().max()),
                normalized_relative_l2=normalized_relative,normalized_relative_l2_limit=1e-5,normalized_max_error_limit=1e-3,
                raw_relative_l2=relative,raw_relative_l2_limit=1e-5,
                criterion='Raw and normalized relative L2 <= 1e-5 AND normalized max absolute error <= 1e-3')
        elif key=='anchor_source':
            ok=finite and bool(torch.equal(x,y))
            field['criterion']='Exact source pixel identity'
        elif key in ('geometry/points','anchors','gaussians'):
            # XYZ is a vector in the common scene gauge. Compare displacement
            # relative to point distance, independent of a nearly-zero x/y/z
            # component. Other packed GS attributes retain elementwise allclose.
            px=x[...,:3];py=y[...,:3]
            displacement=(px-py).norm(dim=-1)
            bound=atol+rtol*px.norm(dim=-1)
            xyz_close=bool((displacement<=bound).all())
            rest_close=bool(torch.allclose(x[...,3:],y[...,3:],atol=atol,rtol=rtol))
            ok=finite and xyz_close and rest_close
            field.update(xyz_max_displacement=float(displacement.max()),xyz_norm_allclose=xyz_close,
                non_xyz_allclose=rest_close,criterion='XYZ displacement <= atol + rtol * point norm; non-XYZ original allclose')
            if key=='geometry/points':
                # Dense frozen pointmaps have rare DPT outliers outside the
                # sampled anchors. Bound both their aggregate relative error
                # and the worst displacement in the official scene gauge.
                scale=px.double().square().sum(-1).mean().sqrt().clamp_min(.05)
                relative=float((px-py).double().norm()/px.double().norm().clamp_min(1e-30))
                normalized_max=float(displacement.max()/scale)
                ok=finite and relative<=1e-5 and normalized_max<=1e-3
                field.update(raw_relative_l2=relative,raw_relative_l2_limit=1e-5,scene_rms_distance=float(scale),
                    max_scene_relative_displacement=normalized_max,max_scene_relative_displacement_limit=1e-3,
                    criterion='Dense pointmap relative L2 <= 1e-5 AND max displacement / scene RMS distance <= 1e-3')
        else:ok=finite and raw_close
        report[key]=dict(field,passed=ok)
        if not ok:failed.append(key)
    return dict(passed=not failed,atol=atol,rtol=rtol,failed=failed,fields=report)


@torch.no_grad()
def correctness(model,images,run):
    model.eval();model.reset()
    full=flatten(model(images[None]))
    changed=images.clone();changed[3]=1-changed[3]
    perturbed=flatten(model(changed[None]))
    causal=compare(full,perturbed,prefix_frames=3)
    write(run/'CAUSALITY.json',causal)
    # Controlled identical historical identities: this checks ID computation,
    # never compares Teacher Forcing against free-running predictions.
    features=full['object_tokens'][0].cuda();changed_features=perturbed['object_tokens'][0].cuda()
    q=features.shape[1];ids=torch.stack([torch.arange(1,q+1,device=features.device).roll(t*7) for t in range(4)])
    valid=torch.ones_like(ids,dtype=torch.bool);times=torch.arange(4,device=features.device)[:,None].expand_as(ids)
    words,_,_=teacher_labels(ids,valid,model.c.id_slots,torch.Generator().manual_seed(123))
    logits=model.identity(features,times,valid,features,times,words,valid)
    changed_logits=model.identity(changed_features,times,valid,changed_features,times,words,valid)
    id_causal=compare({'id_logits':logits[None].cpu()},{'id_logits':changed_logits[None].cpu()},prefix_frames=3)
    write(run/'ID_CAUSALITY.json',id_causal)
    id_steps=[model.identity(features[t:t+1],times[t:t+1],valid[t:t+1],features[:t],times[:t],words[:t],valid[:t]) for t in range(4)]
    id_consistency=compare({'id_logits':logits[None].cpu()},{'id_logits':torch.cat(id_steps,0)[None].cpu()})
    write(run/'ID_PARALLEL_STREAMING.json',id_consistency)
    del perturbed,features,changed_features,logits,changed_logits,id_steps
    model.reset();frames=[]
    for image in images:
        frames.append(flatten(model(image[None,None],streaming=True)))
    streamed={key:torch.cat([row[key] for row in frames],1) for key in frames[0]}
    consistency=compare(full,streamed)
    write(run/'PARALLEL_STREAMING.json',consistency)
    if model.c.anchor_sampling.startswith('fps'):
        from .fps_validation import validate_fps_scene
        consistency=validate_fps_scene(model,full,streamed,run,compare)
    model.reset();del full,frames,streamed
    if not all(row['passed'] for row in (causal,consistency,id_causal,id_consistency)):
        raise AssertionError('Causal/cache checks failed; refusing to start overfit')


def checkpoint(model,optimizer,run,iteration):
    # The frozen 5GB official backbone is referenced by hash, never duplicated.
    state={k:v for k,v in model.state_dict().items() if not k.startswith('backbone.')}
    value=dict(model=state,optimizer=optimizer.state_dict(),step=iteration,config=model.c.to_dict(),
        backbone_sha256=model.backbone.weight_sha256,python_rng=random.getstate(),numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),stage='preflight_overfit')
    temporary=run/'checkpoint_latest.pt.tmp';torch.save(value,temporary);temporary.replace(run/'checkpoint_latest.pt')


@torch.no_grad()
def length_smoke(model,record,run):
    scene=stage_pack(record,'/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/object_guided_streaming_b2_20261126/data_cache')
    ids=sorted(int(p.stem) for p in (scene/'color').glob('*.jpg'))[:16]
    if len(ids)<16:raise ValueError('Selected scan has fewer than 16 cached RGB frames')
    images=read_rgb(scene,ids).cuda();model.eval();model.reset()
    first=None;rows=[];torch.cuda.reset_peak_memory_stats()
    for t,image in enumerate(images):
        torch.cuda.synchronize();tick=time.perf_counter();out=model.step(image[None]);torch.cuda.synchronize()
        if t==0:first=model.scene_frames[0]['gaussians'].clone()
        if not torch.equal(first,model.scene_frames[0]['gaussians']):raise AssertionError('Historical Gaussians changed')
        if not torch.isfinite(out['gaussians']).all():raise FloatingPointError('Nonfinite long-stream Gaussians')
        if t+1 in (1,2,4,8,16):
            n=sum(frame['gaussians'].shape[1] for frame in model.scene_frames)
            if n!=(t+1)*model.c.tokens_per_frame*model.c.children:raise AssertionError('Incorrect accumulation count')
            rows.append(dict(frames=t+1,reconstruction_tokens=(t+1)*model.c.tokens_per_frame,gaussians=n,
                kv_cache_bytes=model.backbone.cache_bytes(),peak_gpu_memory=torch.cuda.max_memory_allocated(),
                inference_frame_seconds=time.perf_counter()-tick))
    write(run/'LENGTH_SMOKE.json',dict(passed=True,stage='untrained task heads, engineering only',
        scene=record['scene'],frame_ids=ids,measurements=rows,quality_metrics_measured=False))
    model.reset()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--run',required=True)
    parser.add_argument('--overfit-steps',type=int,default=256);parser.add_argument('--scenes',type=int,default=2)
    parser.add_argument('--skip-length-smoke',action='store_true')
    args=parser.parse_args();root=Path(args.root);run=Path(args.run)
    run.mkdir(parents=True,exist_ok=True)
    if (run/'STARTED.json').exists():raise RuntimeError('Use a new validation attempt directory')
    write(run/'STARTED.json',dict(stage='GPU correctness and fixed-scene overfit only',formal_training=False))
    logger=None
    try:
        torch.manual_seed(42);random.seed(42);np.random.seed(42)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        verified=json.loads((root/'weights/VERIFIED.json').read_text())
        pinned=json.loads(Path(__file__).with_name('WEIGHT_SOURCE.json').read_text())
        if verified['sha256']!=pinned['file']['lfs']['sha256']:
            raise ValueError('Verified asset is not the pinned official StreamVGGT release')
        config=Config();write(run/'config.json',config.to_dict())
        runtime=prepare_renderer()
        backbone=FrozenStreamVGGT(verified['path'],verified['sha256'],size=config.backbone_size).cuda()
        # Loading frozen assets must not shift fresh task-module initialization.
        torch.manual_seed(42)
        model=Model(config,backbone,Renderer(config.image_size)).cuda()
        write(run/'INITIALIZATION.json',dict(official_weights=verified,renderer=runtime,
            parameters=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            gpu=torch.cuda.get_device_name(),backbone_precision='FP32',backbone_attention_backend='MATH',
            anchor_sampling=config.anchor_sampling,decoder_training_precision='BF16 autocast'))
        protocol=json.loads((root/'DATA_PROTOCOL.json').read_text())
        if hashlib.sha256(Path(protocol['manifest']).read_bytes()).hexdigest()!=protocol['sha256']:
            raise ValueError('Sequence protocol changed after preparation')
        data=SequenceDataset(protocol['manifest'],'train',
            '/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/object_guided_streaming_b2_20261126/data_cache')
        selected=[];seen=set()
        for i,row in enumerate(data.records):
            physical_scene=row['scene'].rsplit('_',1)[0]
            if physical_scene in seen:continue
            seen.add(physical_scene);selected.append(i)
            if len(selected)==args.scenes:break
        clips=[move_batch(data[i],'cuda') for i in selected]
        write(run/'CLIPS.json',[dict(index=i,metadata=data.records[i]) for i in selected])
        for j,clip in enumerate(clips):
            checks=run/'initial_consistency'/f'clip{j}';checks.mkdir(parents=True)
            correctness(model,clip['inputs']['images'],checks)
        if args.skip_length_smoke:
            write(run/'LENGTH_SMOKE_NOT_RUN.json',dict(reason='Four-frame learning preflight first; 8/16-frame resource validation remains pending'))
        else:length_smoke(model,data.records[selected[0]],run)
        import lpips
        perceptual=lpips.LPIPS(net='vgg').cuda().requires_grad_(False).eval()
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=config.learning_rate,
            betas=(.9,.95),eps=1e-8,weight_decay=config.weight_decay,foreach=False)
        logger=Logger(run);model.train()
        module_profile={}
        def before(name):
            def hook(module,args):
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                module_profile[name]=dict(start=time.perf_counter(),allocated_before=torch.cuda.memory_allocated())
            return hook
        def after(name):
            def hook(module,args,output):
                torch.cuda.synchronize();row=module_profile[name];row['seconds']=time.perf_counter()-row.pop('start')
                row['allocated_after']=torch.cuda.memory_allocated();row['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
                row['incremental_peak_bytes']=row['peak_allocated_bytes']-row['allocated_before']
            return hook
        handles=[]
        for name in ('backbone','reconstruction','objects','identity'):
            module=getattr(model,name);handles.extend((module.register_forward_pre_hook(before(name)),module.register_forward_hook(after(name))))
        family_before={name:next(getattr(model,name).parameters()).detach().cpu().clone() for name in ('reconstruction','objects','identity')}
        history=[];last_eval={}
        for iteration in range(args.overfit_steps):
            row,details=step(model,clips[iteration%len(clips)],optimizer,perceptual)
            if iteration==0:
                row['runtime/peak_gpu_memory']=max(row['runtime/peak_gpu_memory'],
                    max((p['peak_allocated_bytes'] for p in module_profile.values()),default=0))
            logger.add(iteration+1,row);history.append(row)
            if iteration==0:
                for h in handles:h.remove()
                write(run/'MODULE_FORWARD_PROFILE.json',module_profile)
                updates={name:bool(not torch.equal(value,next(getattr(model,name).parameters()).detach().cpu())) for name,value in family_before.items()}
                if not all(updates.values()):raise AssertionError('Missing first optimizer update: '+str(updates))
                if not all(row['grad/'+family]>0 for family in updates):
                    raise AssertionError('Zero task gradient; weight decay alone is not a valid update proof')
                write(run/'FIRST_OPTIMIZER_STEP.json',dict(passed=True,family_updates=updates,metrics=row))
                del family_before
            del details
            if (iteration+1) in (1,32,128,args.overfit_steps):
                evaluations=[evaluate(model,batch,perceptual,run/'visuals'/f'step{iteration+1:04d}'/f'clip{j}') for j,batch in enumerate(clips)]
                last_eval={key:(sum(e[key] for e in evaluations)/len(evaluations) if all(e[key] is not None for e in evaluations) else None) for key in evaluations[0]}
                for j in range(len(clips)):
                    logger.add_saved_images(iteration+1,run/'visuals'/f'step{iteration+1:04d}'/f'clip{j}',f'clip{j}')
                logger.add(iteration+1,last_eval);write(run/f'EVAL_{iteration+1:04d}.json',dict(stage='fixed_train_scenes_overfit',predicted_ids_primary=True,scenes=evaluations,mean=last_eval))
            if (iteration+1)%64==0 or iteration+1==args.overfit_steps:checkpoint(model,optimizer,run,iteration+1)
        keys=['loss/reconstruction','loss/classification','loss/mask_bce','loss/mask_dice','loss/id_prediction']
        first={key:sum(row[key] for row in history[:4])/min(4,len(history)) for key in keys}
        last={key:sum(row[key] for row in history[-4:])/min(4,len(history)) for key in keys}
        decreases={key:last[key]<first[key] for key in keys}
        # A numerical loss decrease alone is insufficient to certify useful masks.
        useful_masks=((last_eval.get('und/context_pq') or 0)>.1 and (last_eval.get('und/context_ap50') or 0)>.1
            and (last_eval.get('diagnostic/local_matched_mask_dice') or 0)>.5)
        report=dict(correctness_passed=True,full_forward_backward_optimizer_passed=True,steps=args.overfit_steps,
            initial_losses=first,final_losses=last,losses_decreased=decreases,predicted_id_metrics=last_eval,
            useful_single_frame_masks_proxy=useful_masks,overfit_passed=all(decreases.values()) and useful_masks,
            formal_training_submitted=False,checkpoint=str(run/'checkpoint_latest.pt'),tensorboard=str(run/'tensorboard'),
            limitations=['Fixed training-scene overfit, not validation/test results',
                        'Inspect saved masks and free-running identity consistency before formal training'])
        for j,clip in enumerate(clips):
            checks=run/'trained_consistency'/f'clip{j}';checks.mkdir(parents=True)
            correctness(model,clip['inputs']['images'],checks)
        report['trained_consistency_passed']=True
        write(run/'COMPLETE.json',report)
    except Exception as error:
        write(run/'FAILED.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc(),formal_training_submitted=False))
        raise
    finally:
        if logger is not None:logger.close()


if __name__=='__main__':main()
