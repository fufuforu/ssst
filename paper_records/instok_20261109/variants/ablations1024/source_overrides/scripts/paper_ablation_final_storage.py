"""Small optimizer audits and one verified final model on the blocks filesystem."""
from pathlib import Path
import fcntl,os,shutil,uuid
import torch
from scripts.factorial_final_checkpoint import save_final


def audit_optimizer_local(adam,updates):
    """Inspect local ZeRO moments in place; never consolidate or serialize them."""
    state=adam.optim.state
    assert state,'No local optimizer state'
    families={id(p):g['family'] for g in adam.param_groups for p in g['params']}
    rec_steps=[];under_steps=[]
    for parameter,values in state.items():
        step=int(values['step']);assert 0<step<=updates
        assert all(bool(torch.isfinite(v).all()) for v in values.values() if torch.is_tensor(v)),'Nonfinite optimizer state'
        family=families[id(parameter)]
        (rec_steps if family=='reconstruction' else under_steps).append(step)
    assert rec_steps and all(step==updates for step in rec_steps),'Reconstruction optimizer update count differs'
    return dict(status='PASSED',finite=True,states=len(state),reconstruction_states=len(rec_steps),
        reconstruction_steps=updates,understanding_states=len(under_steps),
        understanding_step_min=min(under_steps) if under_steps else None,
        understanding_step_max=max(under_steps) if under_steps else None,
        optimizer_saved=False,optimizer_consolidated=False)


def save_final_checkpoint(payload,final_path,workspace_path):
    final_path=Path(final_path);workspace_path=Path(workspace_path)
    assert not {'optimizer','ema'}&set(payload),'Final task weights only'
    assert payload['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    assert not final_path.exists() and not workspace_path.exists() and not workspace_path.is_symlink()
    final_path.parent.mkdir(parents=True,exist_ok=True)
    workspace_path.parent.mkdir(parents=True,exist_ok=True)
    # Serialize only publication, not training; capacity is checked inside save_final.
    lock=final_path.parents[2]/'final_checkpoint_publish.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        receipt=save_final(payload,final_path)
        os.symlink(str(final_path.resolve()),workspace_path)
        assert workspace_path.resolve()==final_path.resolve()
        assert workspace_path.stat().st_ino==final_path.stat().st_ino
        return dict(**receipt,final_path=str(final_path),workspace_link=str(workspace_path),
            storage='final_task_weights_only_blocks',optimizer_saved=False,ema_saved=False,
            exact_payload_readback=True,published_sha256_verified=True)


def check_destination(final_path,workspace_path):
    final_path=Path(final_path);workspace_path=Path(workspace_path)
    assert not final_path.exists() and not workspace_path.exists() and not workspace_path.is_symlink()
    final_path.parent.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(final_path.parent).free
    if free<8*1024**3:raise OSError('Need8GiB free on final checkpoint filesystem before training')
    probe=final_path.parent/('.write_probe_'+uuid.uuid4().hex)
    data=os.urandom(4096)
    try:
        with probe.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        assert probe.read_bytes()==data,'Final checkpoint filesystem readback failed'
    finally:probe.unlink(missing_ok=True)
    return dict(status='PASSED',final_path=str(final_path),free_bytes=free,minimum_free_bytes=8*1024**3,
        model_file_created=False,optimizer_saved=False)
