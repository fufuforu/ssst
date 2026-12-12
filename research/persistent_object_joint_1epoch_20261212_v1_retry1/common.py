import hashlib,json,os,random
from pathlib import Path
import numpy as np
import torch
from streamid.config import Config
from streamid.distilled_backbone import DistilledStreamVGGT
from streamid.rendering import Renderer
from streamid.runtime import prepare_renderer
from joint_model import JointModel,attach_arm

ROOT=Path(__file__).resolve().parent
ARMS=('A','B','C')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False)+'\n');tmp.replace(path)
def seed(deterministic=True):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    torch.use_deterministic_algorithms(deterministic);torch.backends.cudnn.deterministic=deterministic
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
def create(arm,device='cuda'):
    # Full task training differentiates grid_sample and other CUDA operators
    # which cannot run under strict deterministic-algorithm mode. Match the
    # original joint-training policy; seed, sampler and paired init stay fixed.
    seed(deterministic=False);c=Config();c.epochs=1
    pin=json.loads((ROOT/'OFFICIAL_WEIGHTS.json').read_text())
    backbone=DistilledStreamVGGT(pin['path'],pin['sha256'],size=c.backbone_size)
    model=attach_arm(JointModel(c,backbone),arm).to(device)
    if str(device)!='cpu':prepare_renderer();model.renderer=Renderer(c.image_size)
    assert all(not p.requires_grad for p in model.backbone.teacher.parameters())
    assert all(p.requires_grad for n,p in model.named_parameters() if not n.startswith('backbone.teacher.'))
    return model
def state_hash(model,include=lambda name:True):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        if name.startswith('backbone.teacher.') or not include(name):continue
        h.update(name.encode());h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def core_hash(model):return state_hash(model,lambda n:not n.startswith('objects.persistent_state.'))
def family_hashes(model):
    families={'student_camera':'backbone.student_camera.','student_depth':'backbone.student_depth.',
        'reconstruction':'reconstruction.','objects':'objects.','identity':'identity.','ome':'ome.'}
    result={k:state_hash(model,lambda n,prefix=v:n.startswith(prefix) and not n.startswith('objects.persistent_state.')) for k,v in families.items()}
    if model.arm=='C':result['updater']=state_hash(model,lambda n:n.startswith('objects.persistent_state.'))
    return result
