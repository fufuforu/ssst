"""Bind a future completed parent endpoint; exact D token expansion and warm start."""
from pathlib import Path
import json,os
from scripts.verified_runtime_stage import sha

def resolve_source(cfg):
    binding=json.loads(Path(cfg['source_binding']).read_text())
    assert binding['status']=='PASSED' and binding['parent_run']==cfg['parent_run']
    assert binding['source_checkpoint']==cfg['source_checkpoint'] and binding['parent_code_sha']==cfg['parent_code_sha']
    assert binding['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    assert len(binding['source_sha256'])==64
    return dict(cfg,source_sha256=binding['source_sha256'])

def bind_source(run,cfg):
    import torch
    parent=Path(cfg['parent_run']);complete=json.loads((parent/'train/TRAINING_COMPLETE.json').read_text())
    assert complete['status']=='PASSED' and complete['code_sha']==cfg['parent_code_sha'] and complete['full_updates']==4172 and complete['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    opt=json.loads((parent/'train/OPTIMIZER_ENDPOINT_AUDIT.json').read_text());assert opt['finite'] and opt['reconstruction_steps']==4172
    for rank in range(8):
        r=json.loads((parent/f'train/UPDATE_AUDIT_rank{rank:02d}.json').read_text());assert r['status']=='PASSED' and r['DDP_replicas_equal'] and r['all_parameter_sha256']==opt['all_parameter_sha256']
    p=Path(cfg['source_checkpoint']);digest=sha(p);saved=torch.load(p,map_location='cpu',mmap=True,weights_only=False)
    assert saved['progress']==complete['progress'];meta=saved['meta'];assert meta['code_sha']==cfg['parent_code_sha'] and meta['source_sha256']==cfg['parent_source_initial_sha256']
    for k in ['manifest_sha256','heldout_sha256','cohort_sha256','adaptation_receipt','adaptation_code_sha','geometry_protocol','camera_protocol']:assert meta[k]==cfg[k],k
    assert meta['token_count']==1024 and meta['context_views']==2 and not meta['scene_scale_head']
    assert saved['optimizer_audit']['finite'] and saved['optimizer_audit']['step']==4172
    expected=dict(meta['config'],max_superpoints=999);assert cfg['config']==expected and meta['config']['max_superpoints']==512
    receipt=dict(status='PASSED',parent_run=str(parent),parent_code_sha=cfg['parent_code_sha'],source_checkpoint=str(p),source_sha256=digest,progress=saved['progress'],source_parameter_sha256=opt['all_parameter_sha256'],source_omega_identity=meta['omega_identity'],source_SAM_identity=meta['sam_identity'])
    dest=Path(cfg['source_binding']);assert not dest.exists(),'Source already bound; do not duplicate'
    with dest.open('x') as f:json.dump(receipt,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    assert json.loads(dest.read_text())==receipt
    return receipt

def initialize_tensors(model,source,cfg):
    import torch
    from scripts.native_joint4_support import task_state,tensor_sha
    from scripts.view24_support import expanded_tensor,TOKEN_TABLES
    target=task_state(model);assert set(target)==set(source)
    proof={};copied=0
    with torch.no_grad():
        for name,t in target.items():
            value=expanded_tensor(name,source[name],4096);assert t.shape==value.shape and t.dtype==value.dtype,name
            t.copy_(value);assert torch.equal(t.cpu(),value.cpu()),name
            if name in TOKEN_TABLES:
                assert torch.equal(t[:1024].cpu(),source[name].cpu());proof[name]=dict(shape=list(t.shape),source_prefix_exact=True,sha256=tensor_sha(t))
            else:assert t.shape==source[name].shape;copied+=1
    assert len(proof)==2
    return dict(status='PASSED',copied_unchanged_tensors=copied,expanded_tables=proof,new_optimizer=True,token_count=4096,context_views=4)

def initialize(model,saved,cfg):
    assert saved['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    assert saved['meta']['code_sha']==cfg['parent_code_sha']
    assert saved['meta']['omega_identity']==model.frozen_omega.source_identity
    assert saved['meta']['sam_identity']==model.sam_proposals.source_identity
    assert model.config.to_dict()==dict(saved['meta']['config'],max_superpoints=999)
    return initialize_tensors(model,saved['model'],cfg)
