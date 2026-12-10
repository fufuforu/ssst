"""Lightweight updater/optimizer/RNG checkpoints; base weights remain read-only."""
import random
from pathlib import Path
import numpy as np
import torch

def save(model,optimizer,path,step,variant,base):
    from common import frozen_hash
    from streamid.persistent_state import PersistentStateUpdater
    assert frozen_hash(model)==base
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(variant=variant,step=step,state={k:v.detach().cpu().clone() for k,v in model.objects.persistent_state.state_dict().items()},optimizer=optimizer.state_dict(),frozen_sha256=base,
        cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state())
    tmp=path.with_suffix('.tmp');torch.save(payload,tmp)
    ck=torch.load(tmp,map_location='cpu',weights_only=False)
    fresh=PersistentStateUpdater(model.c.object_dim,variant);fresh.load_state_dict(ck['state'],strict=True)
    assert all(torch.equal(v,fresh.state_dict()[k]) for k,v in payload['state'].items())
    tmp.replace(path);torch.set_rng_state(payload['cpu_rng'])
    return path

def restore(model,path,optimizer=None,rng=False):
    from common import frozen_hash
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['variant']==model.objects.persistent_state.variant and ck['frozen_sha256']==frozen_hash(model)
    model.objects.persistent_state.load_state_dict(ck['state'],strict=True)
    if optimizer is not None:optimizer.load_state_dict(ck['optimizer'])
    if rng:
        torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['cuda_rng']);random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng'])
    return ck['step']
