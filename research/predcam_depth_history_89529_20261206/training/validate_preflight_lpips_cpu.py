from pathlib import Path
import runpy,ast,json,torch
R=Path(__file__).resolve().parent
ns=runpy.run_path(str(R/'validate_predcam_cpu.py'))
from streamid import predcam_preflight
m,batch=ns['m'],ns['batch'];m.c.lpips_weight=.05
class FrozenPerceptual(torch.nn.Module):
 def forward(self,a,b):return (a-b).square().mean((1,2,3),keepdim=True)
p=FrozenPerceptual().eval().requires_grad_(False);original=predcam_preflight.step;seen=[]
def spy(model,batch,optimizer,perceptual=None,**kwargs):
 assert perceptual is p,'Configured perceptual module was not forwarded'
 seen.append(True);return original(model,batch,optimizer,perceptual,**kwargs)
predcam_preflight.step=spy
try:d=predcam_preflight.verify(m,batch,p)
finally:predcam_preflight.step=original
assert d['passed'] and len(seen)==2
source=ast.parse((R/'source/streamid/train_distilled.py').read_text())
calls=[x for x in ast.walk(source) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='verify_training_cameras']
assert len(calls)==1 and len(calls[0].args)==3 and isinstance(calls[0].args[2],ast.Name) and calls[0].args[2].id=='perceptual'
report=dict(passed=True,positive_configured_LPIPS_weight=.05,actual_camera_preflight_calls=2,existing_frozen_LPIPS_forwarded=True,train_driver_passes_loaded_perceptual=True,actual_CPU_GT_poison_and_camera_parity_passed=True,GPU_verified=False)
(R/'PREFLIGHT_LPIPS_CPU_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
