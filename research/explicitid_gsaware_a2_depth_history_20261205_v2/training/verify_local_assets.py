from pathlib import Path
import hashlib,json,os
r=Path(__file__).resolve().parent;pin=json.loads((r/'LOCAL_PERCEPTUAL_WEIGHTS.json').read_text());path=Path(pin['path']);assert path.is_file() and not path.is_symlink()
assert path.resolve().parent==(Path(os.environ['TORCH_HOME'])/'hub/checkpoints').resolve()
h=hashlib.sha256()
with path.open('rb') as f:
 for x in iter(lambda:f.read(8*1024**2),b''):h.update(x)
assert h.hexdigest()==pin['sha256'],'Local VGG16 weights differ'
linear=Path(pin['LPIPS_linear_weights']);assert linear.is_file() and hashlib.sha256(linear.read_bytes()).hexdigest()==pin['LPIPS_linear_weights_sha256']
print('Local LPIPS VGG16 weights verified; no download needed',flush=True)
