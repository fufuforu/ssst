"""Restore an interrupted optimizer trajectory, without changing its budget."""
import random
import numpy as np
import torch


def restore(model, optimizer, saved, cfg, rank, world, state_fn):
    step=cfg['resume_step']
    assert saved['progress']==dict(epoch=step//1043,update_in_epoch=step%1043,full_updates=step)
    assert saved['meta']['world_size']==world==4
    assert saved['meta']['gradient_accumulation_steps']==2
    for key in ['manifest_sha256','heldout_sha256','camera_protocol','required_budget_native_options']:
        assert saved['meta'][key]==cfg[key],key
    assert saved['meta']['config']==model.config.to_dict()
    assert saved['meta']['omega_identity']==model.frozen_omega.source_identity
    assert saved['meta']['sam_identity']==model.sam_proposals.source_identity
    target=state_fn(model);assert target.keys()==saved['model'].keys()
    frozen={n for n,p in model.named_parameters() if not p.requires_grad}
    with torch.no_grad():
        for n,t in target.items():
            old=saved['model'][n];assert old.shape==t.shape and old.dtype==t.dtype,n
            if n in frozen:assert torch.equal(t.cpu(),old),('Frozen task tensor changed',n)
            else:t.copy_(old)
    current=optimizer.state_dict() if not hasattr(optimizer,'consolidate_state_dict') else None
    # ZeRO's public param_groups retain names and order before consolidation.
    assert [g['parameter_names'] for g in optimizer.param_groups]==[g['parameter_names'] for g in saved['optimizer']['param_groups']]
    optimizer.load_state_dict(saved['optimizer'])
    assert len(saved['rng_by_rank'])==world
    return saved['rng_by_rank'][rank]


def restore_rng(rng,cuda=True):
    random.setstate(rng['python']);np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch_cpu'])
    if cuda:torch.cuda.set_rng_state(rng['torch_cuda'])
