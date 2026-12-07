import json,hashlib,copy
from pathlib import Path
import torch
from streamid.config import Config
from streamid.model import Model
from streamid.distilled_backbone import DistilledStreamVGGT
from streamid.rendering import Renderer
from streamid.runtime import prepare_renderer
from streamid.ria_identity import RIAIdentity
ROOT=Path(__file__).resolve().parent
BASE=Path('/space/mawb/streamvggt_novelcamgrad_multidistill_20261206_v1')
VARIANTS=['B0c','B1','B2','B3']
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def load(device='cuda'):
    state=torch.load(BASE/'run/checkpoints/step_004172/model.pt',map_location='cpu',weights_only=False,mmap=True)
    assert state['step']==4172 and state['epoch']==4 and state['budget']==4172
    c=Config(**state['config']);pin=json.loads((ROOT/'OFFICIAL_WEIGHTS.json').read_text())
    assert c.context_views==2 and c.novel_views==2 and c.id_new_threshold==0.18864953517913818
    torch.manual_seed(42)
    backbone=DistilledStreamVGGT(pin['path'],pin['sha256'],size=c.backbone_size)
    model=Model(c,backbone)
    expected={k for k in model.state_dict() if not k.startswith('backbone.teacher.')}
    assert set(state['model'])==expected
    result=model.load_state_dict(state['model'],strict=False)
    assert not result.unexpected_keys and all(k.startswith('backbone.teacher.') for k in result.missing_keys)
    del state
    model.to(device).eval().requires_grad_(False)
    if str(device)!='cpu':prepare_renderer();model.renderer=Renderer(c.image_size)
    return model
def make_heads(model,trained=False):
    heads={v:RIAIdentity(model.c,model.identity,v).to(next(model.parameters()).device) for v in VARIANTS}
    if trained:
        receipt=json.loads((ROOT/'run/TRAIN_COMPLETE.json').read_text());assert receipt['updates']==4172 and receipt['world']==8
        for v,h in heads.items():
            p=ROOT/'checkpoints'/f'{v}.pt';assert digest(p)==receipt['checkpoints'][v]
            ck=torch.load(p,map_location='cpu',weights_only=False);assert ck['step']==4172 and ck['variant']==v
            h.load_state_dict(ck['head'],strict=True);h.eval().requires_grad_(False)
    return heads

def id_loss(head,output,target,raw_gt,valid):
    """Exactly ExplicitIdentity's NLL + instance-balanced association + gate BCE."""
    from torch.nn import functional as F
    logits=output['log_probs'];zero=sum(p.sum()*0 for p in head.parameters() if p.requires_grad)
    old=valid&(target!=head.slots);new=valid&(target==head.slots)
    nll=F.nll_loss(logits[valid],target[valid]) if valid.any() else zero
    if old.any():
        conditional=logits[:,:head.slots].log_softmax(-1)
        per=-conditional[old].gather(1,target[old,None]).squeeze(-1)
        assoc=torch.stack([per[raw_gt[old]==g].mean() for g in raw_gt[old].unique()]).mean()
    else:assoc=zero
    gate_logit=logits[:,-1]-torch.logsumexp(logits[:,:head.slots],-1)
    parts=[]
    if old.any():parts.append(F.binary_cross_entropy_with_logits(gate_logit[old],torch.zeros_like(gate_logit[old])))
    if new.any():parts.append(F.binary_cross_entropy_with_logits(gate_logit[new],torch.ones_like(gate_logit[new])))
    gate=torch.stack(parts).mean() if parts else zero
    return head.c.lambda_id*(nll+head.c.id_association_weight*assoc+head.c.id_gate_weight*gate)+zero
