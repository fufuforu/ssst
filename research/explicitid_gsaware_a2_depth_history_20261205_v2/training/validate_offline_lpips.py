from pathlib import Path
import os,json,hashlib,socket,urllib.request
r=Path(__file__).resolve().parent
os.environ['TORCH_HOME']=str(r/'runtime/cache/torch')
def forbidden(*a,**k):raise RuntimeError('Network access forbidden in offline LPIPS check')
socket.create_connection=forbidden;urllib.request.urlopen=forbidden
import torch
import lpips
torch.set_num_threads(2)
model=lpips.LPIPS(net='vgg',verbose=False).eval().requires_grad_(False)
torch.manual_seed(42);a=(torch.rand(1,3,32,32)*2-1).requires_grad_();b=torch.rand_like(a)*2-1
loss=model(a,b).mean();assert torch.isfinite(loss) and loss>0;loss.backward();assert torch.isfinite(a.grad).all() and a.grad.abs().sum()>0
pin=json.loads((r/'LOCAL_PERCEPTUAL_WEIGHTS.json').read_text());internal=Path(lpips.__file__).parent/'weights/v0.1/vgg.pth'
record=dict(passed=True,network_forbidden=True,constructor='lpips.LPIPS(net=vgg)',random_backbone_used=False,CPU_forward_and_input_gradient_passed=True,loss=float(loss.detach()),TORCH_HOME=os.environ['TORCH_HOME'],vgg16_sha256=pin['sha256'],LPIPS_linear_weights=str(internal),LPIPS_linear_weights_sha256=hashlib.sha256(internal.read_bytes()).hexdigest(),GPU_verified=False)
(r/'OFFLINE_LPIPS_CPU_VALIDATION.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))
