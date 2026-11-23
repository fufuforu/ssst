"""Fresh native reconstruction + baseline understanding, 8337 windows x4 epochs."""
from pathlib import Path
import sys
import os
ROOT=Path(os.environ['SP_BASE_CODE']);sys.path.insert(0,str(ROOT))
from scripts.runtime_bootstrap import prepare_runtime
prepare_runtime(ROOT)
import argparse,datetime,hashlib,json,math,os,random,subprocess,time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.optim import ZeroRedundancyOptimizer
from native_scannet.runtime import renderer
from native_scannet.render_contract import verify as render_contract
from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted as AnchorQPUnposedGT
from tokengs.models.instok_metric_omega import initialize_adapted_zero
from scripts.verified_runtime_stage import load_run_config
from scripts.scannet_data_snapshot import verify_job_snapshot
from sprecon.sam_cache_parity import install_caches as install_readonly_caches
from scripts.membership_geometry_sdpa import install as install_sdpa
from sprecon.validation import verify_anchor_output
from sprecon.model import install
from tokengs.models.unified_superpoints import UnifiedQueryConfig
from tokengs.options import config_defaults
from scripts.train_dual_stream_v1 import cohorts,build_batch,digest,MANIFEST,HELDOUT
from scripts.dual_stream_training_policy import epoch_order,lr_factor
from scripts.dual_stream_frozen_cache import cpu_tree,atomic_torch_save
from scripts.native_joint4_support import task_state,initialize_zero,install_caches,tensor_sha,verify_online_native_inputs,verify_native_unit_bridge,FrozenStateAudit,FrozenStateViolation
from native_scannet.core import schedule
from scripts.instok_numeric_stability import clip_independent_branches,gradient_failure_details


def write(p,d):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)


class Task(torch.nn.Module):
    def __init__(self,model,perceptual):
        super().__init__();self.model=model;self.perceptual=perceptual
        object.__setattr__(model,'perceptual',perceptual)
    def forward(self,batch,step):
        output,m=self.model.step_loss(batch,step=step,understanding_weight=min(1.,(step+1)/1043))
        if step<2:
            verify_anchor_output(self.model,output['prediction'],step)
            out=Path(self.model._anchor_diagnostic_config['run_root'])/('smoke' if self.model._anchor_smoke else 'train')
            write(out/f'GEOMETRY_VALIDITY_{step+1}_rank{int(os.environ["RANK"]):02d}.json',self.model.geometry_validity_audit)
        assert output['prediction']['target_camera_calibration']['protocol']=='Unposed_RGB_K_fixed_metric_GT_render_scale_ablation_v1'
        if step==0:
            out=Path(self.model._anchor_diagnostic_config['run_root'])/('smoke' if self.model._anchor_smoke else 'train')
            write(out/f'ISOLATION_rank{int(os.environ["RANK"]):02d}.json',isolation(m['loss_recon'],m['loss_understanding'],self.model))
            write(out/f'GT_CAMERA_CONTRACT_rank{int(os.environ["RANK"]):02d}.json',output['prediction']['target_camera_calibration'])
        numbers={k:float(v.detach()) if torch.is_tensor(v) else float(v) for k,v in m.items()
                 if isinstance(v,(int,float)) or torch.is_tensor(v) and v.numel()==1}
        if not all(math.isfinite(v) for v in numbers.values()):raise FloatingPointError('Nonfinite metrics')
        return m['loss'],numbers,m['loss_recon'],m['loss_understanding']


def isolation(lr,lu,model):
    from scripts.factorial_contract import graph_isolation
    return graph_isolation(lr,lu,list(model.core.reconstruction.parameters()),[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('core.reconstruction.')])


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    run=a.run_root;cfg=load_run_config(run);assert cfg['physical_render']['units_per_meter']==.15 and cfg['physical_render']['near_m']==.1 and cfg['physical_render']['far_m']==100.;verify_job_snapshot(cfg);out=run/('smoke' if a.smoke else 'train')
    rank,local,world=(int(os.environ[n]) for n in ('RANK','LOCAL_RANK','WORLD_SIZE'))
    assert world==8;torch.cuda.set_device(local);device=torch.device('cuda',local)
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=45));renderer();install_sdpa()
    assert cfg['base_code_sha']=='f82acb35f7480d82342fa8b2edc46077722419d8'
    assert not (out/f'STARTED_rank{rank:02d}.json').exists() and not (out/'checkpoint_latest.pt').exists()
    if not a.smoke:
        gate=json.loads((run/'smoke/SMOKE_PASSED.json').read_text())
        assert gate['status']=='PASSED' and gate['world_size']==8 and gate['updates']==len(cfg['smoke_offsets']) and gate['smoke_offsets']==cfg['smoke_offsets'] and gate['camera_protocol']==cfg['camera_protocol'] and gate['code_sha']==cfg['code_sha']
    # Hash the large source once per node, then share proof; it is a ZERO source.
    if rank==0:
        for path,key in [(cfg['source_checkpoint'],'source_sha256'),(MANIFEST,'manifest_sha256'),(HELDOUT,'heldout_sha256'),(cfg['cohort'],'cohort_sha256')]:assert digest(path)==cfg[key]
    dist.barrier()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    saved=torch.load(cfg['source_checkpoint'],map_location='cpu',mmap=True,weights_only=False)
    opt=config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=4);config=UnifiedQueryConfig(**saved['meta']['config'])
    ARCH=cfg['architecture'];model=AnchorQPUnposedGT(opt,config=config,scene_scale_head=False,adaptation_config=cfg).to(device)
    proof=initialize_adapted_zero(model,saved,cfg);del saved
    install(model,cfg['arm'])
    model._anchor_diagnostic_config=cfg;model._anchor_smoke=a.smoke
    write(out/f'INITIALIZATION_rank{rank:02d}.json',proof)
    if a.smoke and rank==0:
        write(out/'NATIVE_RENDER_CONTRACT.json',render_contract(device))
        write(out/'UNIT_BRIDGE_GPU_CONTRACT.json',verify_native_unit_bridge(device))
        from scripts.unposed_metric_render_contract import verify as verify_metric_render
        write(out/'PHYSICAL_RENDER_CONTRACT.json',verify_metric_render(model,device))
    dist.barrier()
    cache_counts=install_readonly_caches(model,cfg['readonly_frozen_cache'])
    required=cfg['required_update_parameters'];initial={n:tensor_sha(p) for n,p in model.named_parameters() if n in required}
    assert set(initial)==set(required)
    names={n:p for n,p in model.named_parameters() if p.requires_grad};groups=[]
    for family in ['reconstruction','understanding']:
        for wd in [0.,.05]:
            selected=[n for n,p in names.items() if ('reconstruction' if n.startswith('core.reconstruction.') else 'understanding')==family and (0. if p.ndim<2 or getattr(p,'_no_weight_decay',False) else .05)==wd]
            groups.append(dict(params=[names[n] for n in selected],parameter_names=selected,weight_decay=wd,lr=1e-4,family=family))
    assert sum(len(g['params']) for g in groups)==len(names)
    adam=ZeroRedundancyOptimizer(groups,optimizer_class=torch.optim.AdamW,lr=1e-4,betas=(.9,.95),eps=1e-8,foreach=False)
    import lpips
    perceptual=lpips.LPIPS(net='vgg',verbose=False).to(device).eval().requires_grad_(False)
    task=Task(model,perceptual)
    frozen_audit=FrozenStateAudit(model)
    ddp=DistributedDataParallel(task,device_ids=[local],broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True)
    write(out/f'FROZEN_DDP_INIT_rank{rank:02d}.json',frozen_audit.after_ddp())
    meta=dict(cfg,architecture=ARCH,config=config.to_dict(),omega_identity=model.frozen_omega.source_identity,
              sam_identity=model.sam_proposals.source_identity,epochs=4,world_size=8,global_batch=8)
    write(out/f'STARTED_rank{rank:02d}.json',meta)
    windows,_,_=cohorts();orders=[epoch_order(len(windows),e) for e in range(4)]
    assert all(len(v)==8344 for v in orders)
    # EMA lives on CPU: no extra native-width model on the 24GB training GPU.
    ema=None # Storage-only policy: live final weights scored; no EMA affects optimization.
    if rank==0:
        common=hashlib.sha256();count=0;extra=0
        for n,p in model.named_parameters():
            if not p.requires_grad:continue
            if n.startswith('core.reconstruction.scene_scale_head.'):
                extra+=p.numel();continue
            common.update(n.encode());common.update(p.detach().cpu().contiguous().numpy().tobytes());count+=p.numel()
        assert extra==(6145 if cfg['scene_scale_head'] else 0)
        write(out/'INITIALIZATION_IDENTITY.json',dict(seed=42,source_sha256=cfg['source_sha256'],required_parameter_sha256=initial,zero_optimizer=True,architecture=ARCH,common_trainable_parameter_sha256=common.hexdigest(),common_trainable_parameter_count=count,extra_parameters=extra,scene_scale_head=cfg['scene_scale_head']))
    dist.barrier()
    from torch.utils.tensorboard import SummaryWriter
    writer=SummaryWriter(str(run/('smoke_tensorboard' if a.smoke else 'tensorboard'))) if rank==0 else None
    log=(out/f'updates_rank{rank:02d}.jsonl').open('x');limit=len(cfg['smoke_offsets']) if a.smoke else 4172;started=time.monotonic();active=set()
    surface_observed=torch.zeros(2,device=device)
    for update_index in range(limit):
        step=(cfg['smoke_offsets'][update_index] if a.smoke else update_index)
        tick=time.monotonic();model.train();adam.zero_grad(set_to_none=True)
        index=orders[step//1043][(step%1043)*8+rank];batch=build_batch(opt,windows[index],device)
        if a.smoke and step==0:
            from scripts.smoke_v4init_isolated import validate_batch_contract
            write(out/f'BATCH_CONTRACT_rank{rank:02d}.json',validate_batch_contract(batch,windows[index]))
            with model.context_inputs(batch['images_input'],batch['intrinsics_all'][:,:2]):
                write(out/f'ONLINE_NATIVE_INPUT_rank{rank:02d}.json',verify_online_native_inputs(model,batch['images_input']))
        weights=schedule(step,4172)
        for group in adam.param_groups:group['lr']=weights['lr'] if group['family']=='reconstruction' else 1e-4*lr_factor('full',step,4172)
        loss,metrics,lr,lu=ddp(batch,step)
        # Graph isolation was verified inside Task.forward, before DDP output wrapping.
        loss.backward()
        if update_index in (0,limit-1):
            new_gradients={n:float(torch.linalg.vector_norm(p.grad,dtype=torch.float64)) if p.grad is not None else 0. for n,p in names.items() if '.sp_initializer.' in n or '.sp_centers.' in n}
            assert all(math.isfinite(v) and v>0 for v in new_gradients.values()),str(new_gradients)
            write(out/f'SUPERPOINT_GRADIENTS_{step+1}_rank{rank:02d}.json',new_gradients)
        if cfg['arm'] in ('B2','B3'):
            support=model.core.reconstruction.sp_centers.last
            metrics.update(support_fallback_fraction=float(support['fallback'].float().mean()),support_residual_mean=float(support['residual'].norm(dim=-1).mean()),support_limit_mean=float(support['limit'].mean()),support_weight_entropy=float(-(support['weights']*support['weights'].clamp_min(1e-12).log()).sum(-1).mean()))
        surface=model.core.reconstruction.sp_centers.last
        surface_observed+=torch.stack(((surface['component_count']>1).sum(),surface['component_count'].numel()*torch.ones((),device=device)))
        metrics.update(surface_components_mean=float(surface['component_count'].float().mean()),surface_multicomponent_fraction=float((surface['component_count']>1).float().mean()),surface_singleton_child_fraction=float((surface['count']==1).float().mean()),surface_cross_component_weight=float(surface['weights'].masked_fill(surface['allowed'],0).sum()),surface_child_extent_mean=float(surface['centers'].std(-2).norm(dim=-1).mean()),surface_residual_limit_ratio=float((surface['residual'].abs()/surface['limit'][...,None].clamp_min(1e-12)).mean()))
        allocation=model.core.reconstruction.sp_initializer.last
        metrics.update(superpoint_count=allocation['superpoints'],repeated_anchor_fraction=allocation['repeated_anchor_fraction'],min_superpoint_points=min(allocation['point_counts']),max_superpoint_points=max(allocation['point_counts']))
        if rank==0 and (a.smoke or (step+1)%100==0):
            write(out/f'ALLOCATION_{step+1}.json',allocation)
        if update_index in (0,limit-1):
            grads={n:float(torch.linalg.vector_norm(names[n].grad,dtype=torch.float64)) if names[n].grad is not None else 0. for n in required}
            assert all(math.isfinite(v) and v>0 for v in grads.values()),str(grads)
            write(out/f'GRADIENTS_{step+1}_rank{rank:02d}.json',dict(status='PASSED',gradients=grads))
        active.update(n for n,p in names.items() if p.grad is not None)
        try:
            branch_norms=clip_independent_branches(adam)
        except FloatingPointError as error:
            write(out/f'GRADIENT_FAILURE_{step+1}_rank{rank:02d}.json',dict(status='FAILED',update=step+1,source_index=index,rank=rank,error=str(error),bad_parameters=gradient_failure_details(names),forward_metrics=metrics))
            raise
        norm=math.sqrt(sum(v*v for v in branch_norms.values()));assert math.isfinite(norm)
        adam.step()
        if ema is not None:
            with torch.no_grad():
                for n,p in names.items():ema[n].lerp_(p.detach().cpu(),1-.9995)
        try:frozen_audit.verify_step()
        except FrozenStateViolation as error:
            write(out/f'FROZEN_FAILURE_rank{rank:02d}.json',dict(status='FAILED',update=step+1,details=error.details));raise
        model.core.reconstruction.anchor_final=None;model.core.reconstruction.anchor_seed=None
        del loss,lr,lu,batch;torch.cuda.synchronize()
        audit=model.geometry_validity_audit
        rejected=sum(sum(v) for v in audit['rejected_points_per_view']);valid=sum(sum(v) for v in audit['valid_points_per_view'])
        metrics.update(geometry_rejected_fraction=rejected/(rejected+valid),gradient_norm_reconstruction=branch_norms['reconstruction'],gradient_norm_understanding=branch_norms['understanding'])
        metrics.update(update=step+1,epoch=step//1043,source_index=index,seconds=time.monotonic()-tick,gradient_norm=norm,
                       branch_gradient_norms=branch_norms,understanding_weight=min(1.,(step+1)/1043),peak_allocated_bytes=torch.cuda.max_memory_allocated(),schedule=weights)
        log.write(json.dumps(metrics,allow_nan=False)+'\n');log.flush()
        keys=['loss','loss_recon','loss_understanding','psnr','psnr_context','psnr_novel','l1','seconds','gradient_norm','scene_scale','chamfer','visibility','geometry_rejected_fraction','gradient_norm_reconstruction','gradient_norm_understanding']
        mean=torch.tensor([metrics[k] for k in keys],dtype=torch.float64,device=device);dist.all_reduce(mean);mean/=world
        if writer is not None:
            for k,v in zip(keys,mean.tolist()):writer.add_scalar('train/'+k,v,step+1)
            for k in metrics:
                if k.startswith(('surface_','support_')):writer.add_scalar('structure/'+k,metrics[k],step+1)
            writer.add_scalar('lr/native',weights['lr'],step+1)
            writer.add_scalar('lr/understanding',1e-4*lr_factor('full',step,4172),step+1)
            if (step+1)%10==0:writer.flush()
        if rank==0 and (a.smoke or (step+1)%10==0):print(json.dumps(metrics),flush=True)
        if not a.smoke and ((step+1)==100 or (step+1)%250==0 or (step+1)%1043==0):
            # Consolidate and save at epoch boundaries only, rolling atomic
            # checkpoint; all ranks participate in optimizer-state gathering.
            rng_by_rank=[None]*world
            dist.all_gather_object(rng_by_rank,dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state()))
            adam.consolidate_state_dict(to=0)
            if rank==0:
                optim=adam.state_dict()
                atomic_torch_save(dict(model=cpu_tree(task_state(model)),optimizer=optim,ema=ema,
                    progress=dict(epoch=(step+1)//1043,update_in_epoch=(step+1)%1043,full_updates=step+1),meta=meta,rng_by_rank=rng_by_rank),out/'checkpoint_latest.pt')
                del optim
            dist.barrier()
    dist.all_reduce(surface_observed)
    if a.smoke:assert surface_observed[0]>0,'No multi-component tokens in actual smoke inputs; refuse formal B3'
    if rank==0:write(out/'SURFACE_OBSERVATIONS.json',dict(multicomponent_tokens=int(surface_observed[0]),observed_tokens=int(surface_observed[1]),fraction=float(surface_observed[0]/surface_observed[1])))
    log.close()
    write(out/f'FROZEN_ENDPOINT_rank{rank:02d}.json',frozen_audit.finish())
    changed={n:tensor_sha(names[n])!=initial[n] for n in required};assert all(changed.values())
    digest_model=hashlib.sha256()
    for n,p in model.named_parameters():
        if n in names:digest_model.update(n.encode());digest_model.update(p.detach().cpu().contiguous().numpy().tobytes())
    hashes=[None]*8;dist.all_gather_object(hashes,digest_model.hexdigest());assert len(set(hashes))==1
    write(out/f'UPDATE_AUDIT_rank{rank:02d}.json',dict(status='PASSED',updates=limit,required_changed=changed,
        all_parameter_sha256=hashes[0],DDP_replicas_equal=True,frozen_versions_equal=True,active_parameter_names=sorted(active)))
    if rank==0:
        if not a.smoke:
            saved=torch.load(out/'checkpoint_latest.pt',map_location='cpu',mmap=True,weights_only=False)
            recids=[i for g in saved['optimizer']['param_groups'] for n,i in zip(g['parameter_names'],g['params']) if n.startswith('core.reconstruction.')]
            assert all(int(saved['optimizer']['state'][i]['step'])==4172 for i in recids)
            finite=all(torch.isfinite(t).all() for state in saved['optimizer']['state'].values() for t in state.values() if torch.is_tensor(t))
            assert finite
            write(out/'OPTIMIZER_ENDPOINT_AUDIT.json',dict(status='PASSED',finite=True,reconstruction_steps=4172,states=len(saved['optimizer']['state']),all_parameter_sha256=hashes[0]))
            atomic_torch_save(dict(model=saved['model'],progress=saved['progress'],meta=saved['meta'],optimizer_audit=dict(status='PASSED',step=4172,finite=True)),out/'checkpoint_final_live.pt')
            final=torch.load(out/'checkpoint_final_live.pt',map_location='cpu',mmap=True,weights_only=False)
            verify_hash=hashlib.sha256()
            for n in names:
                verify_hash.update(n.encode());verify_hash.update(final['model'][n].contiguous().numpy().tobytes())
            assert verify_hash.hexdigest()==hashes[0]
            # Delete only this run's newly-created rolling optimizer checkpoint, after an exact final-model audit.
            # Retain optimizer checkpoint for recovery/provenance.
            del final,saved

        write(out/('SMOKE_PASSED.json' if a.smoke else 'TRAINING_COMPLETE.json'),dict(status='PASSED',code_sha=cfg['code_sha'],updates=limit,
            world_size=8,global_batch=8,full_updates=limit,elapsed_seconds=time.monotonic()-started,
            frozen_updates=0,gradient_isolation_verified=True,cache_counts_rank0=cache_counts,
            smoke_weights_used_for_training=False,camera_protocol=cfg['camera_protocol'],smoke_offsets=cfg['smoke_offsets'] if a.smoke else None,progress=dict(epoch=0 if a.smoke else 4,update_in_epoch=limit if a.smoke else 0,full_updates=limit)))
        writer.close()
    dist.barrier();dist.destroy_process_group()


if __name__=='__main__':main()
