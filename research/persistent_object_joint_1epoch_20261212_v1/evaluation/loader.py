import json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
def load_model(device,arm=None,checkpoint=None):
    if arm not in ('A','B','C'):raise ValueError('Specify joint-training arm A/B/C')
    from common import create
    run=ROOT/'runs'/arm
    if checkpoint is None:
        done=json.loads((run/'COMPLETE.json').read_text());assert done['status']=='COMPLETED' and done['updates']==1043
        marker=json.loads((run/'CHECKPOINT.json').read_text());checkpoint=Path(marker['directory'])/'model.pt'
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    assert payload['arm']==arm and payload['budget']==1043 and payload['config']['epochs']==1
    model=create(arm,device);assert payload['config']==model.c.to_dict()
    pin=json.loads((ROOT/'OFFICIAL_WEIGHTS.json').read_text());assert payload['official_sha256']==pin['sha256']
    missing=model.load_state_dict(payload['model'],strict=False)
    expected={k for k in model.state_dict() if k.startswith('backbone.teacher.')}
    assert not missing.unexpected_keys and set(missing.missing_keys)==expected
    model.eval().requires_grad_(False)
    return model,dict(passed=True,arm=arm,task_step=payload['step'],task_epochs=1,source_checkpoint=str(checkpoint),new_training_updates=0)
