"""Check final model/shard metadata without loading optimizer tensors to GPU."""
from pathlib import Path
import hashlib,json,sys
import torch
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'source'))
from streamid.config import Config
torch.set_num_threads(2)
settings=json.loads((R/'CONFIG.json').read_text());T=Path(settings['training_root'])
assert settings['training_job']==89557
assert json.loads((T/'run/POSTRUN_VERIFICATION_89557.json').read_text())['passed']
receipt=json.loads((T/'run/CHECKPOINT.json').read_text());folder=Path(receipt['directory'])
state=torch.load(folder/'model.pt',map_location='cpu',weights_only=False,mmap=True)
assert state['step']==4172 and state['epoch']==4 and state['offset']==0 and state['budget']==4172 and state['world']==8
assert state['official_sha256']==json.loads((R/'OFFICIAL_WEIGHTS.json').read_text())['sha256']
assert state['config']==Config().to_dict()
assert not any(n.startswith('backbone.teacher.') for n in state['model'])
assert any(n.startswith('backbone.student_camera.') for n in state['model'])
assert any(n.startswith('backbone.student_depth.') for n in state['model'])
key_count=len(state['model']);del state
rows=[]
for rank in range(8):
    p=folder/f'rank{rank}.pt'
    local=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
    assert local['step']==4172 and local['rank']==rank and local['world']==8
    assert local['partition'] and local['rng'] and local['optimizer']['state']
    rows.append(dict(rank=rank,bytes=p.stat().st_size,optimizer_entries=len(local['optimizer']['state'])));del local
report=dict(passed=True,training_job=89557,checkpoint=str(folder/'model.pt'),step=4172,epoch=4,model_key_count=key_count,config_matches_sealed_source=True,student_camera_and_depth_present=True,optimizer_shards=rows,strict_state_dict_load='checked in evaluation worker on GPU',GPU_verified=False)
(R/'FINAL_CHECKPOINT_CPU_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
