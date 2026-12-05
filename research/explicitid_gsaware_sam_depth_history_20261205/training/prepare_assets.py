from pathlib import Path
import json,hashlib,os,shutil
R=Path(__file__).resolve().parent
assert R.resolve().is_relative_to(Path('/space/mawb').resolve())
source=Path('/space/mawb/.cache/torch/hub/checkpoints/vgg16-397923af.pth')
expected='397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for data in iter(lambda:f.read(8*1024**2),b''):h.update(data)
 return h.hexdigest()
assert sha(source)==expected
destination=R/'runtime/cache/torch/hub/checkpoints/vgg16-397923af.pth'
assert destination.resolve().is_relative_to(R.resolve())
destination.parent.mkdir(parents=True,exist_ok=True)
if not destination.exists():
 try:os.link(source,destination)
 except OSError:shutil.copyfile(source,destination)
assert sha(destination)==expected
linear=Path('/space/mawb/streamvggt_2view_adapt_a2sam2048_20261202_v1/runtime/environment/lib/python3.11/site-packages/lpips/weights/v0.1/vgg.pth')
assert sha(linear)=='a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868'
(R/'LOCAL_PERCEPTUAL_WEIGHTS.json').write_text(json.dumps(dict(path=str(destination),source=str(source),sha256=expected,LPIPS_linear_weights=str(linear),LPIPS_linear_weights_sha256=sha(linear)),indent=2)+'\n')
print('Pinned LPIPS assets ready; no download or job submission')
