"""One-time content/optimizer/RNG audit of the preserved2250-update checkpoint."""
import hashlib,json,sys
from pathlib import Path
import torch


def audit(source,destination):
    torch.set_num_threads(4)
    source=Path(source);s=torch.load(source,map_location='cpu',mmap=True,weights_only=False)
    assert s['progress']==dict(epoch=2,update_in_epoch=164,full_updates=2250)
    assert s['meta']['world_size']==4 and s['meta']['gradient_accumulation_steps']==2 and s['meta']['global_batch']==8
    assert s['meta']['config']['dim']==1024
    assert s['meta']['required_budget_native_options']==dict(num_gs_tokens=4096,num_gaussians_per_token=16)
    assert len(s['rng_by_rank'])==4
    for family,values in [('model',s['model']),('optimizer',s['optimizer']['state'])]:
        for key,value in values.items():
            tensors=value.values() if isinstance(value,dict) else [value]
            assert all(not torch.is_tensor(t) or torch.isfinite(t).all() for t in tensors),(family,key)
    reconstruction=[i for g in s['optimizer']['param_groups'] for name,i in zip(g['parameter_names'],g['params']) if name.startswith('core.reconstruction.')]
    assert all(int(s['optimizer']['state'][i]['step'])==2250 for i in reconstruction)
    for r in s['rng_by_rank']:assert set(r)=={'python','numpy','torch_cpu','torch_cuda'}
    h=hashlib.sha256()
    with source.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    result=dict(status='PASSED',source=str(source),sha256=h.hexdigest(),bytes=source.stat().st_size,progress=s['progress'],model_tensors=len(s['model']),optimizer_states=len(s['optimizer']['state']),rng_ranks=4,finite_all_model_optimizer=True,remaining_updates=1922)
    Path(destination).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':audit(sys.argv[1],sys.argv[2])
