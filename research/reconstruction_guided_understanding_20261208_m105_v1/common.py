import json,hashlib,random
from pathlib import Path
import numpy as np
import torch
from streamid.config import Config
from streamid.distilled_backbone import DistilledStreamVGGT
from streamid.rendering import Renderer
from streamid.runtime import prepare_renderer
from streamid.history_understanding import HistoryUnderstanding
from ugo_model import GuidedModel
ROOT=Path(__file__).resolve().parent
BASE=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/streamvggt_novelcamgrad_multidistill_20261206_v1')
VARIANTS=['U0','U1','U2','U3']
def write(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def seed():
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
def load(variant,device='cuda',trained=False):
    seed();ck=torch.load(BASE/'run/checkpoints/step_004172/model.pt',map_location='cpu',weights_only=False,mmap=True)
    assert ck['step']==4172 and ck['epoch']==4
    c=Config(**ck['config']);pin=json.loads((ROOT/'OFFICIAL_WEIGHTS.json').read_text())
    backbone=DistilledStreamVGGT(pin['path'],pin['sha256'],size=c.backbone_size)
    model=GuidedModel(c,backbone)
    expected={k for k in model.state_dict() if not k.startswith('backbone.teacher.')};assert set(ck['model'])==expected
    missing=model.load_state_dict(ck['model'],strict=False);assert not missing.unexpected_keys and all(k.startswith('backbone.teacher.') for k in missing.missing_keys)
    b0c_path=ROOT/'reference/B0c.pt';original_receipt=json.loads((ROOT/'reference/RIA_TRAIN_COMPLETE.json').read_text())
    assert sha(b0c_path)==original_receipt['checkpoints']['B0c']
    idck=torch.load(b0c_path,map_location='cpu',weights_only=False);assert idck['variant']=='B0c' and idck['step']==4172
    model.identity.load_state_dict(idck['head'],strict=True)
    del ck,idck
    model.requires_grad_(False)
    # Exactly the same original parameter scope in every arm; SAM initialization stays fixed.
    for name,p in model.objects.named_parameters():
        if name.startswith(('layers.','classifier.','anchor_projection.','object_projection.')) or name=='logit_scale':p.requires_grad_(True)
    if variant!='U0':model.objects.history_guidance=HistoryUnderstanding(c,variant)
    if trained:
        receipt=json.loads((ROOT/f'run/{variant}/COMPLETE.json').read_text());assert receipt['updates']==4172
        p=Path(receipt['checkpoint']);assert sha(p)==receipt['sha256']
        state=torch.load(p,map_location='cpu',weights_only=False);assert state['variant']==variant and state['step']==4172
        expected={n for n,p in model.objects.named_parameters() if p.requires_grad}
        assert set(state['trainable_objects'])==expected
        model.objects.load_state_dict(state['trainable_objects'],strict=False)
    model.to(device)
    if str(device)!='cpu':prepare_renderer();model.renderer=Renderer(c.image_size)
    return model.eval()
def frozen_hash(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad or name.startswith('backbone.teacher.'):continue
        h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
