import json,hashlib,random,os
from pathlib import Path
import numpy as np
import torch
from streamid.config import Config
from streamid.distilled_backbone import DistilledStreamVGGT
from streamid.rendering import Renderer
from streamid.runtime import prepare_renderer
from ugo_model import GuidedModel
from persistent_state import PersistentStateUpdater
ROOT=Path(__file__).resolve().parent
BASE=Path('/space/mawb/streamvggt_novelcamgrad_multidistill_20261206_v1')
VARIANTS=['P0','P1a','P1b','P2a','P2b']
def write(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def seed():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
def load(variant,device='cuda',trained=False):
    if variant not in VARIANTS:raise ValueError(variant)
    seed();ck=torch.load(BASE/'run/checkpoints/step_004172/model.pt',map_location='cpu',weights_only=False,mmap=True)
    assert ck['step']==4172 and ck['epoch']==4
    c=Config(**ck['config']);pin=json.loads((ROOT/'OFFICIAL_WEIGHTS.json').read_text())
    backbone=DistilledStreamVGGT(pin['path'],pin['sha256'],size=c.backbone_size)
    model=GuidedModel(c,backbone)
    expected={k for k in model.state_dict() if not k.startswith('backbone.teacher.')};assert set(ck['model'])==expected
    missing=model.load_state_dict(ck['model'],strict=False);assert not missing.unexpected_keys and all(k.startswith('backbone.teacher.') for k in missing.missing_keys)
    b0c_path=Path('/space/mawb/persistent_object_state_update_20261210_v1/reference/B0c.pt');original_receipt=json.loads((ROOT/'reference/RIA_TRAIN_COMPLETE.json').read_text())
    assert sha(b0c_path)==original_receipt['checkpoints']['B0c']
    idck=torch.load(b0c_path,map_location='cpu',weights_only=False);assert idck['variant']=='B0c' and idck['step']==4172
    model.identity.load_state_dict(idck['head'],strict=True)
    del ck,idck
    if variant in ['P1a','P1b','P2a','P2b']:
        model.objects.persistent_state=PersistentStateUpdater(c.object_dim,variant)
    elif variant=='P0':
        model.objects.persistent_state=None
    model.requires_grad_(False)
    if variant in ['P1a','P1b','P2a','P2b']:
        for parameter in model.objects.persistent_state.parameters():parameter.requires_grad_(True)
    model.to(device)
    if str(device)!='cpu':prepare_renderer();model.renderer=Renderer(c.image_size)
    if trained and variant!='P0':
        receipt=json.loads((ROOT/f'run/{variant}/COMPLETE.json').read_text());assert receipt['status']=='COMPLETED' and receipt['updates']==500
        from persistent_checkpoint import restore
        assert restore(model,receipt['checkpoint'])==500
    return model.eval()
def frozen_hash(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad:continue
        h.update(name.encode());h.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
