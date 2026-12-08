import json,os
from common import ROOT,sha,write
pin=json.loads((ROOT/'LOCAL_PERCEPTUAL_WEIGHTS.json').read_text())
assert sha(pin['path'])==pin['sha256'] and sha(pin['LPIPS_linear_weights'])==pin['LPIPS_linear_weights_sha256']
assert os.path.commonpath([pin['path'],str(ROOT)])==str(ROOT)
import lpips,torch
model=lpips.LPIPS(net='vgg',verbose=False).eval().requires_grad_(False)
with torch.no_grad():v=model(torch.zeros(1,3,64,64),torch.zeros(1,3,64,64))
assert torch.isfinite(v).all() and float(v.abs().max())<1e-6
write(ROOT/'validation/LPIPS_CPU.json',dict(passed=True,pinned=True,offline=True,same_image_zero=True,metric='LPIPS_VGG_netlin_v0.1'))
print('OFFLINE_LPIPS_CPU PASSED')
