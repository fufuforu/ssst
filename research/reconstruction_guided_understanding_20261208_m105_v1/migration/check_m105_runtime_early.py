import os,json,hashlib,platform,time
from pathlib import Path
R=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1')
import torch
torch.set_num_threads(1)
receipt=dict(python=platform.python_version(),torch=torch.__version__,torch_cuda=torch.version.cuda,cuda_available=torch.cuda.is_available(),devices=torch.cuda.device_count())
assert torch.cuda.is_available() and torch.cuda.device_count()==8,receipt
cards=[]
for i in range(8):
 with torch.cuda.device(i):
  a=torch.arange(1024,device='cuda',dtype=torch.float32);b=(a*a).sum();torch.cuda.synchronize()
  assert float(b)>0
  cards.append(dict(index=i,name=torch.cuda.get_device_name(i),total_bytes=torch.cuda.get_device_properties(i).total_memory,free_bytes=torch.cuda.mem_get_info(i)[0],kernel_passed=True))
receipt['GPUs']=cards
# The exact pinned extension must load on this host; no automatic compilation fallback.
import streamid.runtime as renderer_runtime
renderer_runtime.PIN=R/"assets/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so"
from streamid.runtime import prepare_renderer
receipt['renderer']=prepare_renderer()
from streamid.rendering import Renderer
renderer=Renderer(32)
gs=torch.zeros(1,16,23,device='cuda');gs[...,2]=2;gs[...,3]=.5;gs[...,4:7]=.03;gs[...,7]=1;gs[...,11:14]=.5
features=torch.ones(1,16,1,device='cuda',requires_grad=True)
pose=torch.eye(4,device='cuda')[None,None];k=torch.tensor([[32.,0.,16.],[0.,32.,16.],[0.,0.,1.]],device='cuda')[None,None]
out=renderer(gs,features,pose,k,detach_geometry_for_masks=True)
assert all(torch.isfinite(x).all() for x in out.values())
out['masks'].sum().backward();assert features.grad is not None and features.grad.abs().sum()>0
receipt.update(passed=True,renderer_forward=True,renderer_membership_backward=True)
(R/'migration/RUNTIME_CUDA_RENDERER.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt,indent=2),flush=True)
