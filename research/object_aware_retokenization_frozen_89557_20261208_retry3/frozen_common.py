from pathlib import Path
import sys,random,json,hashlib,copy
import numpy as np
import torch
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
from streamid.config import Config
from streamid.distilled_backbone import DistilledStreamVGGT
from streamid.sequential_front import SequentialFrontModel
from streamid.rendering import Renderer
from streamid.runtime import prepare_renderer

PREFIXES=('ome.fusion.','ome.anchor_query.')
def is_new(name):return name.startswith(PREFIXES)
def seed():
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
def configure_frozen(model,train=True):
    model.requires_grad_(False)
    model.ome.fusion.requires_grad_(train and model.ome.variant in ['R2','R3'])
    model.ome.anchor_query.requires_grad_(train and model.ome.variant in ['R2','R3'])
    model.train(train)
    # Frozen frontend/heads are deterministic feature producers. The original
    # OME parameters stay frozen even though its owner dispatches training.
    for module in [model.backbone,model.reconstruction,model.objects,model.identity]:module.eval()
    return model
def frozen_digest(model,include_teacher=False):
    h=hashlib.sha256();count=0
    for n,v in model.state_dict().items():
        if is_new(n) or (n.startswith('backbone.teacher.') and not include_teacher):continue
        h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes());count+=1
    return dict(sha256=h.hexdigest(),tensors=count,teacher_excluded=not include_teacher,teacher_pinned_frozen=True)
def load_model(arm,device='cuda',trained=False):
    seed();prepare_renderer()
    base=json.loads((R/'BASE_SOURCE.json').read_text());pin=json.loads((R/'OFFICIAL_WEIGHTS.json').read_text())
    state=torch.load(base['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    assert state['step']==4172 and state['official_sha256']==pin['sha256'] and state['world']==8
    config=dict(state['config'],retoken_variant=arm,frozen_retoken_only=True)
    c=Config(**config);model=SequentialFrontModel(c,DistilledStreamVGGT(pin['path'],pin['sha256'],size=c.backbone_size))
    missing=model.load_state_dict(state['model'],strict=False)
    allowed={n for n in model.state_dict() if n.startswith('backbone.teacher.') or is_new(n)}
    assert not missing.unexpected_keys and set(missing.missing_keys)==allowed
    # Only NEW fusion tensors copy the baseline OME as initialization. Original
    # OME remains independent, frozen and exact for R0/R1/budget probes.
    ome={n:v for n,v in model.ome.state_dict().items() if not n.startswith(('fusion.','anchor_query.'))}
    model.ome.fusion.load_state_dict(ome,strict=True)
    for n,p in model.ome.fusion.named_parameters():
        source=dict(model.ome.named_parameters())[n]
        assert p.data_ptr()!=source.data_ptr() and torch.equal(p,source)
    del state
    if trained and arm in ['R2','R3']:
        receipt=json.loads((R/'run'/arm/'CHECKPOINT.json').read_text());assert receipt['step']==4172
        checkpoint=torch.load(receipt['directory']+'/new_modules.pt',map_location='cpu',weights_only=False)
        expected={n for n in model.state_dict() if is_new(n)}
        assert set(checkpoint['new_model'])==expected
        status=model.load_state_dict(checkpoint['new_model'],strict=False)
        assert not status.unexpected_keys and set(status.missing_keys)==set(model.state_dict())-expected
        del checkpoint
    model=model.to(device);model.renderer=Renderer(c.image_size)
    configure_frozen(model,False)
    return model

def new_state(model):return {n:v.detach().cpu() for n,v in model.state_dict().items() if is_new(n)}
def rng():return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
def restore(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state(s['cuda'])
