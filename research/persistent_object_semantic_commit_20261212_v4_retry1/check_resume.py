import hashlib,json,math
from pathlib import Path
import torch
from streamid.persistent_state import PersistentStateUpdater
root=Path(__file__).resolve().parent
parent=Path('/space/mawb/persistent_object_semantic_commit_20261211_v4')
path=parent/'checkpoints/P1b/step_100.pt'
ck=torch.load(path,map_location='cpu',weights_only=False)
assert ck['step']==100 and ck['variant']=='P1b'
assert ck['frozen_sha256']==json.loads((parent/'gates/P1b_GPU_GATE.json').read_text())['frozen_sha256']
dim=ck['state']['state.1.weight'].shape[1]
updater=PersistentStateUpdater(dim,'P1b');updater.load_state_dict(ck['state'],strict=True)
opt=torch.optim.AdamW(updater.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=.05);opt.load_state_dict(ck['optimizer'])
assert all(torch.equal(v,updater.state_dict()[k]) for k,v in ck['state'].items())
assert all(torch.isfinite(v).all() for v in updater.state_dict().values())
steps=[]
for row in opt.state.values():
 for key,value in row.items():
  if torch.is_tensor(value):assert torch.isfinite(value).all()
 steps.append(int(row['step']))
assert steps and min(steps)==max(steps)==100
for key in ['cpu_rng','cuda_rng','python_rng','numpy_rng']:assert key in ck
rows=[json.loads(x) for x in (root/'run/P1b/train.jsonl').read_text().splitlines()]
assert [x['step'] for x in rows]==list(range(1,101))
assert all(math.isfinite(x['loss']) and math.isfinite(x['gradient_norm']) for x in rows)
proof=dict(status='CPU_RESTORE_VERIFIED',checkpoint=str(path),checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),resume_step=100,remaining_updates=400,total_budget=500,
 optimizer_steps_min=min(steps),optimizer_steps_max=max(steps),RNG_states_present=True,initial_100_update_log_preserved=True,frozen_sha256=ck['frozen_sha256'],old_failure_job=90788,new_training_hardware='single4090 on3dimage-17; cross-GPU bitwise identity not claimed')
(root/'RESUME_PROVENANCE.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
