"""Strict task initialization and cumulative completion gates for two authorized arms."""
from dataclasses import replace
import json
from pathlib import Path
import torch

def read(p):return json.loads(Path(p).read_text())

def build(opt,config,cfg,device,zero_source=None):
    from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted
    from sprecon.budget_variant import install,native_options
    base=replace(config,dim=256)
    model=AnchorQPInstTokAdapted(opt,config=base,scene_scale_head=False,adaptation_config=cfg,native_options=native_options(cfg)).to(device)
    proof=None
    if zero_source is not None:
        from tokengs.models.instok_metric_omega import initialize_adapted_zero
        proof=initialize_adapted_zero(model,zero_source,cfg)
    if cfg['understanding_variant']=='anchor1024':
        from stagea_next.wide import install_wide
        install_wide(model)
        # Keep reconstruction SP input/pool/projection at the original256 width.
        wide=model.config;model.config=base;install(model,cfg);model.config=wide
        model.to(device)
    else:install(model,cfg)
    return model,proof

def initialize_training(opt,saved,cfg,device):
    from scripts.native_joint4_support import task_state
    from tokengs.models.unified_superpoints import UnifiedQueryConfig
    config=UnifiedQueryConfig(**saved['meta']['config'])
    assert saved['meta']['manifest_sha256']==cfg['manifest_sha256'] and saved['meta']['heldout_sha256']==cfg['heldout_sha256']
    expected=dict(epoch=cfg['source_epochs'],update_in_epoch=0,full_updates=cfg['source_updates'])
    assert saved['progress']==expected,('Unexpected source progress',saved['progress'])
    if cfg['continuation']:
        assert config.dim==256 and cfg['understanding_variant']=='semantic256'
        assert saved['meta']['required_budget_native_options']==cfg['required_budget_native_options']
        model,_=build(opt,config,cfg,device)
        assert saved['meta']['omega_identity']==model.frozen_omega.source_identity and saved['meta']['sam_identity']==model.sam_proposals.source_identity
        target=task_state(model);assert target.keys()==saved['model'].keys()
        with torch.no_grad():
            for name,value in target.items():
                old=saved['model'][name];assert value.shape==old.shape and value.dtype==old.dtype,name
                value.copy_(old);assert torch.equal(value.cpu(),old),name
        proof=dict(status='PASSED',source_updates=4172,source_epochs=4,copied_task_tensors=len(target),exact_all_task_tensors=True,optimizer='fresh AdamW1e-5, no old moments loaded; historical fine-tuning policy')
    else:
        assert not saved['optimizer']['state'] and cfg['source_updates']==0
        model,proof=build(opt,config,cfg,device,zero_source=saved)
        proof.update(understanding_variant='fresh1024 anchor cross-attention; no trained understanding/decoder weights',reconstruction_initializer_width=256,understanding_width=1024)
    return model,proof

def make_eval_model(opt,config,cfg,device):return build(opt,config,cfg,device)[0]

def validate_completion(run,cfg):
    run=Path(run);receipt=read(run/'train/TRAINING_COMPLETE.json')
    assert receipt['status']=='PASSED' and receipt['full_updates']==cfg['cumulative_updates']
    assert receipt['progress']==dict(epoch=cfg['cumulative_epochs'],update_in_epoch=0,full_updates=cfg['cumulative_updates'])
    assert receipt['camera_protocol']==cfg['camera_protocol']
    for rank in range(cfg.get('world_size',8)):
        audit=read(run/f'train/UPDATE_AUDIT_rank{rank:02d}.json');frozen=read(run/f'train/FROZEN_ENDPOINT_rank{rank:02d}.json')
        assert audit['status']=='PASSED' and audit['DDP_replicas_equal'] and audit['frozen_versions_equal'] and all(audit['required_changed'].values())
        assert frozen['status']=='PASSED' and frozen['contents_equal']
        assert read(run/f'train/ISOLATION_rank{rank:02d}.json')['status']=='PASSED'
        camera=read(run/f'train/GT_CAMERA_CONTRACT_rank{rank:02d}.json')
        assert camera['protocol']==cfg['camera_protocol'] and not any(camera[k] for k in ['GT_Context_pose_used_for_generation','Target_pose_used_for_generation','Target_RGB_used_for_generation','GT_depth_used_for_generation','GT_baseline_alignment'])
    optimizer=read(run/'train/OPTIMIZER_ENDPOINT_AUDIT.json');assert optimizer['finite'] and optimizer['reconstruction_steps']==4172

def audit_understanding(model,prediction):
    cfg=model._anchor_diagnostic_config;width=cfg['understanding_width'];native=model.core.reconstruction
    assert prediction['unified_query'].shape[-1]==width
    assert native.opt.num_gs_tokens==4096 and native.opt.num_gaussians_per_token==16
    assert native.sp_initializer.pool.config.dim==256
    if cfg['understanding_variant']=='anchor1024':
        assert prediction['cloud']['features'].shape[-1]==1024
        assert all(s['q'].shape[-1]==1024 and s['evidence_attention'].shape[1]==8 and s['evidence_attention'].shape[-1]==4096 for s in prediction['states'])
        assert all(hasattr(v,'anchor_attention') and not hasattr(v,'image_attention') for v in model.core.panoptic.layers.values())
    else:assert all(hasattr(v,'image_attention') and not hasattr(v,'anchor_attention') for v in model.core.panoptic.layers.values())
    root=Path(cfg['run_root'])/('smoke' if model._anchor_smoke else 'train')
    import os
    (root/f'UNDERSTANDING_CONTRACT_rank{int(os.environ["RANK"]):02d}.json').write_text(json.dumps(dict(status='PASSED',width=width,variant=cfg['understanding_variant'],query_count=prediction['num_thing_queries'],reconstruction_initializer_width=256,anchors=4096,children=16),indent=2)+'\n')
