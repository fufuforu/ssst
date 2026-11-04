"""Exact epoch4 initialization; expand only two token tables, preserve all other weights."""
from scripts.instok_D_support import initialize_tensors
def initialize(model,saved,cfg):
    assert saved['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    assert saved['meta']['code_sha']==cfg['parent_code_sha']
    assert saved['meta']['token_count']==1024 and saved['meta']['context_views']==2
    assert saved['meta']['omega_identity']==model.frozen_omega.source_identity
    assert saved['meta']['sam_identity']==model.sam_proposals.source_identity
    assert saved['meta']['config']==model.config.to_dict()==cfg['config']
    proof=initialize_tensors(model,saved['model'],cfg)
    proof.update(context_views=2,max_superpoints=512,source_sha256=cfg['source_sha256'])
    return proof
