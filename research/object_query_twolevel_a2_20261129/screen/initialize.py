"""Fresh understanding initialization; pretrained A2 is the shared frozen input."""
import hashlib,json,sys
import torch
from torch import nn
from .model import QueryModel,make_config
from .native import ROOT


def construct(c,variant,renderer,seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=QueryModel(c,variant,renderer).train();u=model.understanding
        # Equal common heads regardless of branch-specific RNG consumption.
        torch.random.default_generator.manual_seed(seed+1000);u.identity.reset_parameters()
        for number,prefix in enumerate(['class_ln','class_head','mask_head']):
            torch.random.default_generator.manual_seed(seed+1100+number)
            for layer in getattr(u,prefix).modules():
                if isinstance(layer,(nn.Linear,nn.LayerNorm)):layer.reset_parameters()
        torch.random.default_generator.manual_seed(seed+1200);nn.init.normal_(u.stuff,std=.02)
    digest=hashlib.sha256();local=hashlib.sha256()
    for name,p in u.named_parameters():
        if name.startswith(('class_ln.','class_head.','mask_head.','identity.','stuff')):
            digest.update(name.encode());digest.update(p.detach().cpu().numpy().tobytes())
        if name.startswith(('query_initializer.','recon.','ln_h.','proj_h.','proj_m.','ln_x.','W_mask_a.','ln_mask_a.','child_index.','child_mlp.','W_res.')):
            local.update(name.encode());local.update(p.detach().cpu().numpy().tobytes())
    model.a2_understanding_loaded=[];model.proposal_local_sha256=local.hexdigest()
    return model,digest.hexdigest()


if __name__=='__main__':
    variant=sys.argv[1];rows=[]
    for seed in [42,43]:
        model,digest=construct(make_config(ROOT,variant),variant,nn.Identity(),seed)
        rows.append(dict(variant=variant,seed=seed,common_heads_sha256=digest,parameters=sum(p.numel() for p in model.parameters()),
            understanding_initialization='fresh; A2-compatible architecture, no pretrained understanding weights',
            restored_A2_understanding_tensors=[],common_heads_scope=['class_ln','class_head','mask_head','identity','stuff'],proposal_local_sha256=model.proposal_local_sha256,persistent_semantic_parameters=0))
    (ROOT/'reports'/f'CPU_INITIALIZATION_{variant}.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
