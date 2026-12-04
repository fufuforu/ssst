from pathlib import Path
import json,math
import numpy as np
import torch
from rgb_metrics import RGBScorer
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)
x=np.arange(3*32*32,dtype=np.float32).reshape(3,32,32)
a=torch.from_numpy((np.sin(x)*.45+.5).astype(np.float32));b=torch.from_numpy((np.sin(x+.1)*.4+.5).astype(np.float32))
r=RGBScorer('cpu').frame(a,b,0)
keys=['psnr','ssim','png_fixed1_psnr','png_fixed1_ssim','png_original_default_psnr','png_original_default_ssim']
ref=ROOT/'RGB_SIU3R_ENV_REFERENCE.json'
if not ref.exists():ref.write_text(json.dumps({k:r[k] for k in keys},indent=2)+'\n');print('RGB reference written')
else:
 expected=json.loads(ref.read_text());delta={k:r[k]-expected[k] for k in keys}
 assert all(abs(v)<2e-6 for v in delta.values()),delta
 (ROOT/'CPU_RGB_ENV_VALIDATION.json').write_text(json.dumps(dict(passed=True,absolute_differences=delta,reference='SIU3R torchmetrics environment',current_torch=torch.__version__),indent=2)+'\n');print('PASS RGB functions across environments',delta)
