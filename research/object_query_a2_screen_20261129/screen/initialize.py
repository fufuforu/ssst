"""Reproducible CPU initialization, shared by checks and GPU training."""
import hashlib,json,sys
from pathlib import Path
import torch
from torch import nn
from .model import QueryModel,make_config
from .native import ROOT


def construct(c,variant,renderer,seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=QueryModel(c,variant,renderer).train()
        projection=model.understanding.anchor_projection if variant=='v4' else model.understanding.recon
        torch.random.default_generator.manual_seed(seed+1000)
        for layer in projection.modules():
            if isinstance(layer,(nn.Linear,nn.LayerNorm)):layer.reset_parameters()
    digest=hashlib.sha256()
    for name,p in model.understanding.named_parameters():
        if name.startswith(('semantic_update.','class_ln.','class_head.','mask_head.','identity.','stuff')):
            digest.update(name.encode());digest.update(p.detach().cpu().numpy().tobytes())
    for name,p in projection.named_parameters():
        digest.update(('shared_spatial_projection.'+name).encode());digest.update(p.detach().cpu().numpy().tobytes())
    return model,digest.hexdigest()


if __name__=='__main__':
    variant=sys.argv[1];rows=[]
    for seed in [42,43]:
        model,digest=construct(make_config(ROOT,variant),variant,nn.Identity(),seed)
        rows.append(dict(variant=variant,seed=seed,common_heads_sha256=digest,parameters=sum(p.numel() for p in model.parameters())))
    (ROOT/'reports'/f'CPU_INITIALIZATION_{variant}.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
