# SPDX-License-Identifier: Apache-2.0
"""Restore through host memory without retaining a second GPU model."""
import random
import numpy as np
import torch


def restore_training(path, model, optimizer, config, baseline_sha, rank, world):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['baseline_sha256'] != baseline_sha or saved['config'] != config:
        raise ValueError('Resume identity mismatch')
    if saved.get('world_size') != world:
        raise ValueError('Resume world size differs')
    model.load_state_dict(saved['model'], strict=True)
    # PyTorch moves optimizer moments to each parameter's device.
    optimizer.load_state_dict(saved['optimizer'])
    rng = saved['rng_by_rank'][rank]
    torch.set_rng_state(rng['cpu'].cpu())
    torch.cuda.set_rng_state(rng['cuda'].cpu())
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    progress = (saved['updates'], saved['epoch'], saved['next_batch'])
    del rng, saved
    return progress
