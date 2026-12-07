"""Fail closed before GPU work when frozen implementation/receipts differ."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent
for line in (R/'SOURCE_SHA256SUMS').read_text().splitlines():
    sha,name=line.split(None,1);p=R/name.strip()
    assert p.resolve().is_relative_to(R.resolve()) if hasattr(Path,'is_relative_to') else str(p.resolve()).startswith(str(R.resolve())+'/')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha,str(p)
assert json.loads((R/'CPU_VALIDATION.json').read_text())['passed']
assert json.loads((R/'ASSET_VALIDATION.json').read_text())['passed']
assert not list((R/'run').glob('*COMPLETE*')),'Refuse rerun over existing run receipts'
assert not list((R/'run').glob('GPU_GATE*')),'Refuse rerun over existing GPU receipts'
assert not list((R/'run/long').glob('*.json')) and not list((R/'run/short').glob('*.json'))
print('Frozen source/CPU/assets verified; GPU preflight not yet run',flush=True)
