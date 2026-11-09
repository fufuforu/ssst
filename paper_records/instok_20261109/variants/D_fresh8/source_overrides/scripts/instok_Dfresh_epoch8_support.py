"""Exact 4096-to-4096 task-state continuation from the completed fresh4 run."""


def initialize(model, saved, cfg):
    import torch
    from scripts.native_joint4_support import task_state, tensor_sha
    assert saved['progress'] == dict(epoch=4, update_in_epoch=0, full_updates=4172)
    meta = saved['meta']
    assert meta['code_sha'] == cfg['parent_code_sha']
    assert meta['token_count'] == cfg['token_count'] == 4096
    assert meta['context_views'] == cfg['context_views'] == 4
    assert meta['omega_identity'] == model.frozen_omega.source_identity
    assert meta['sam_identity'] == model.sam_proposals.source_identity
    assert meta['config'] == model.config.to_dict() == cfg['config']
    for key in ['manifest_sha256', 'heldout_sha256', 'cohort_sha256',
                'adaptation_code_sha', 'geometry_protocol', 'camera_protocol']:
        assert meta[key] == cfg[key], key
    target, source = task_state(model), saved['model']
    assert set(target) == set(source), 'Exact task schema required'
    tables = {}
    # Validate the complete schema before mutating any destination tensor.
    for name, value in source.items():
        assert target[name].shape == value.shape, name
        assert target[name].dtype == value.dtype, name
    with torch.no_grad():
        for name, value in source.items():
            target[name].copy_(value)
            assert torch.equal(target[name].cpu(), value.cpu()), name
            if name in ('core.reconstruction.gs_tokens', 'core.reconstruction.post_rgb_gs_tokens'):
                assert value.shape[0] == 4096
                tables[name] = dict(shape=list(value.shape), sha256=tensor_sha(target[name]),
                                    all4096_rows_exact=True)
    assert len(tables) == 2
    return dict(status='PASSED', source_sha256=cfg['source_sha256'], token_count=4096,
                context_views=4, max_superpoints=999, copied_unchanged_tensors=len(source),
                token_tables=tables, expanded_tables={}, token_expansion=False,
                source_updates=4172, source_epochs=4, new_optimizer=True)
