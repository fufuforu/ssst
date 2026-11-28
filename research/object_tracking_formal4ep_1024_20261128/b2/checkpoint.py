import random
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist


def rng_state():
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=np.random.get_state())


def restore_rng(rng):
    torch.set_rng_state(rng['cpu'].cpu());torch.cuda.set_rng_state(rng['cuda'].cpu())
    random.setstate(rng['python']);np.random.set_state(rng['numpy'])


def save(path,model,optimizer,update,epoch,next_batch,rank,world,config):
    rng=rng_state();states=[None]*world
    if world>1:
        dist.all_gather_object(states,rng);optimizer.consolidate_state_dict(to=0)
    else:states[0]=rng
    if rank==0:
        # Explicit frozen references save space; every trainable parameter and
        # non-frozen buffer is enumerated, restored with strict key checks.
        parameters={name for name,p in model.named_parameters() if p.requires_grad}
        buffers={name for name,_ in model.named_buffers() if not name.startswith(('encoder.omega.','encoder.sam.'))}
        selected=parameters|buffers
        model_state={name:t.detach().cpu() for name,t in model.state_dict().items() if name in selected}
        if set(model_state)!=selected:raise RuntimeError('Checkpoint task-state key mismatch')
        value=dict(format='b2_task_state_v1',model=model_state,optimizer=optimizer.state_dict(),
                   config=config.to_dict(),updates=update,epoch=epoch,next_batch=next_batch,
                   world_size=world,rng_by_rank=states,frozen_identity=model.encoder.omega.source_identity)
        path=Path(path);temporary=path.with_suffix('.partial')
        torch.save(value,temporary);temporary.replace(path)


def restore(path,model,optimizer,rank,world,c,allow_baseline_loss_change=False):
    saved=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    old=dict(saved['config']);new=c.to_dict()
    if allow_baseline_loss_change:
        for key in ('baseline_understanding_loss','understanding_warmup_updates'):
            old.pop(key,None);new.pop(key,None)
    if saved['format']!='b2_task_state_v1' or old!=new:raise ValueError('Checkpoint config mismatch')
    if saved['world_size']!=world or saved['frozen_identity']!=model.encoder.omega.source_identity:raise ValueError('Checkpoint runtime identity mismatch')
    selected={name for name,p in model.named_parameters() if p.requires_grad}|{name for name,_ in model.named_buffers() if not name.startswith(('encoder.omega.','encoder.sam.'))}
    if set(saved['model'])!=selected:raise ValueError('Checkpoint task keys differ')
    target=model.state_dict()
    with torch.no_grad():
        for name,value in saved['model'].items():
            if target[name].shape!=value.shape:raise ValueError('Checkpoint shape mismatch: '+name)
            target[name].copy_(value)
    if optimizer is not None:optimizer.load_state_dict(saved['optimizer'])
    restore_rng(saved['rng_by_rank'][rank])
    progress=saved['updates'],saved['epoch'],saved['next_batch']
    del saved,target
    return progress
