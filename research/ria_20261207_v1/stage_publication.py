"""Build a reviewable publication snapshot; never publishes weights or credentials."""
import json,shutil,hashlib
from pathlib import Path
from ria_common import ROOT,write
stage=ROOT/'publication/staging';target=stage/'research/ria_20261207_v1';target.mkdir(parents=True,exist_ok=True)
allowed=['source','evaluation/data_adapter.py','evaluation/evaluate.py','evaluation/loader.py','evaluation/selected_metrics.py','evaluation/rgb_metrics.py',
    'validation','reference/BASELINE_89567.json','reference/previous','evaluation/run/SUMMARY.json','evaluation/run/RESULTS_ZH.md','evaluation/run/COMPLETE.json',
    'run/TRAIN_STARTED.json','run/TRAIN_COMPLETE.json']
allowed += [str(p.relative_to(ROOT)) for p in (ROOT/'run').glob('TRAIN_COMPLETE_rank*.json')]
allowed += [p.name for p in ROOT.iterdir() if p.is_file() and (p.suffix in ['.py','.md','.sbatch'] or p.name in ['EXPERIMENT.json','DATA_PROTOCOL.json','OFFICIAL_WEIGHTS.json','BASE_SOURCE.json','SOURCE_SHA256SUMS','SUBMISSION.json','PUBLISH.json'])]
entries=[]
def copy(src,dst):
    if src.is_dir():
        for p in src.iterdir():
            if p.name not in ['__pycache__','smoke']:copy(p,dst/p.name)
    elif src.suffix not in ['.pt','.pth','.safetensors','.so','.npz'] and src.name!='.git' and 'train_rank' not in src.name:
        assert src.stat().st_size<20*1024**2,src
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);entries.append(dict(path=str(dst.relative_to(stage)),sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),bytes=dst.stat().st_size))
for name in allowed:
    src=ROOT/name
    if src.exists():copy(src,target/name)
write(ROOT/'publication/STAGED.json',dict(files=entries,checkpoint_upload=False,dataset_upload=False,status='REVIEWABLE_SNAPSHOT'))
print('PUBLICATION STAGED',len(entries))
