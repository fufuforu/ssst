# SPDX-License-Identifier: Apache-2.0
"""Production inference API: only RGB, K and explicit latent state are accepted."""
import torch
from .factory import build
from .checkpoint import restore
from .config import Config


def load(checkpoint,device='cuda'):
    saved=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
    c=Config(**saved['config']);world=saved['world_size'];del saved
    model=build(c,device)
    # Identity/key checks use the original training world size. Inference does
    # not construct an optimizer or launch a process group.
    restore(checkpoint,model,None,0,world,c)
    return model.eval()


@torch.no_grad()
def step(model,rgb,k,state=None):
    with torch.autocast(rgb.device.type,dtype=torch.bfloat16,enabled=rgb.is_cuda):
        return model.step(rgb,k,state,update=10**9)
