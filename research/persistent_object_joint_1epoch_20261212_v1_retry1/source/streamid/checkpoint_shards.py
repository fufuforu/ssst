"""CPU checkpoint shards; no full optimizer materialization on any GPU."""
from pathlib import Path
import json,os,random,re,shutil,warnings
import numpy as np
import torch
import torch.distributed as dist

def training_budget(config,world,windows=8337):
    if config['epochs']<1 or world<1:raise ValueError('Positive epochs and world required')
    return int(config['epochs'])*((windows+world-1)//world)


def cpu(value):
    if torch.is_tensor(value):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu(v) for v in value)
    return value


def atomic_save(value,path):
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);tmp.replace(path)


def atomic_json(value,path):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def prune_previous_checkpoints(run,directory,step,world):
    """Keep the newest COMMITTED checkpoint; never delete the recovery point first.

    Called only by rank0, after all shards/model were saved and the atomic
    CHECKPOINT.json was committed. A failed save never reaches this function.
    """
    run=Path(run);directory=Path(directory);root=run/'checkpoints'
    receipt=json.loads((run/'CHECKPOINT.json').read_text())
    assert receipt['step']==step and receipt['world']==world
    assert Path(receipt['directory']).resolve()==directory.resolve()
    assert directory.parent.resolve()==root.resolve() and not directory.is_symlink()
    for name in ['model.pt']+[f'rank{i}.pt' for i in range(world)]:
        file=directory/name
        assert file.is_file() and not file.is_symlink() and file.stat().st_size>0
    for old in sorted(root.iterdir()):
        # Restrict deletion to this run's numbered checkpoint directories.
        # Future/in-progress directories are never mistaken for an old commit.
        if not re.fullmatch(r'step_[0-9]{6}',old.name):continue
        if old==directory or int(old.name[5:])>=step:continue
        if old.is_symlink() or not old.is_dir():continue
        if any(p.is_symlink() for p in old.rglob('*')):
            warnings.warn('Skip checkpoint tree containing symlinks: '+str(old));continue
        assert old.resolve().parent==root.resolve()
        shutil.rmtree(old)


def save_sharded(run,model,optimizer,step,epoch,offset,official,config,rng):
    rank=dist.get_rank();world=dist.get_world_size();directory=Path(run)/'checkpoints'/f'step_{step:06d}';directory.mkdir(parents=True,exist_ok=True)
    # Param-to-rank partition is deterministic for the same optimizer groups,
    # world size, and ordered parameters. Save local Adam state without ZeRO
    # broadcasting/temporary CUDA deserialization buffers.
    names={id(p):n for n,p in model.named_parameters()}
    partition=[[names[id(p)] for p in group['params']] for group in optimizer.optim.param_groups]
    atomic_save(dict(optimizer=cpu(optimizer.optim.state_dict()),partition=partition,rng=cpu(rng),step=step,rank=rank,world=world),directory/f'rank{rank}.pt')
    if rank==0:
        weights={k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith('backbone.teacher.')}
        atomic_save(dict(model=weights,arm=getattr(model,'arm','legacy'),step=step,epoch=epoch,offset=offset,budget=training_budget(config,world),official_sha256=official,config=config,world=world),directory/'model.pt')
    dist.barrier()
    if rank==0:
        assert all((directory/f'rank{i}.pt').is_file() for i in range(world))
        atomic_json(dict(step=step,epoch=epoch,offset=offset,budget=training_budget(config,world),format='cpu_optimizer_shards_v1',directory=str(directory),world=world,teacher_included=False,students_included=True),Path(run)/'CHECKPOINT.json')
        try:
            prune_previous_checkpoints(run,directory,step,world)
        except Exception as error:
            # The new recovery point is already committed. A cleanup failure
            # must not invalidate it or strand other ranks at the final barrier.
            warnings.warn('Checkpoint committed, old checkpoint cleanup failed: '+str(error))
    dist.barrier()


def load_sharded(run,model,optimizer,official,config):
    rank=dist.get_rank();world=dist.get_world_size();receipt=json.loads((Path(run)/'CHECKPOINT.json').read_text());directory=Path(receipt['directory'])
    assert receipt['format']=='cpu_optimizer_shards_v1' and receipt['world']==world
    main=torch.load(directory/'model.pt',map_location='cpu',weights_only=False,mmap=True)
    assert main.get('arm','legacy')==getattr(model,'arm','legacy'),'Checkpoint arm mismatch'
    assert main['official_sha256']==official and main['config']==config and main['budget']==training_budget(config,world)
    missing=model.load_state_dict(main['model'],strict=False)
    expected={k for k in model.state_dict() if k.startswith('backbone.teacher.')}
    assert not missing.unexpected_keys and set(missing.missing_keys)==expected
    local=torch.load(directory/f'rank{rank}.pt',map_location='cpu',weights_only=False,mmap=True)
    assert local['step']==main['step'] and local['world']==world and local['rank']==rank
    names={id(p):n for n,p in model.named_parameters()};partition=[[names[id(p)] for p in group['params']] for group in optimizer.optim.param_groups]
    assert local['partition']==partition,'Optimizer parameter partition changed; cannot restore local shards'
    optimizer.optim.load_state_dict(local['optimizer'])
    # ZeRO outer groups drive LR scheduling, local groups drive Adam updates.
    for outer,inner in zip(optimizer.param_groups,optimizer.optim.param_groups):
        for k,v in inner.items():
            if k!='params':outer[k]=v
    result=dict(step=main['step'],epoch=main['epoch'],offset=main['offset'],rng=local['rng'])
    return result
