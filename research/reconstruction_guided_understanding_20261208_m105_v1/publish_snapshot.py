from pathlib import Path
import shutil,json,hashlib,tarfile
from common import ROOT,write
stage=ROOT/'publication/staging';target=stage/'research/reconstruction_guided_understanding_20261208_m105_v1';target.mkdir(parents=True,exist_ok=True)
names=[p.name for p in ROOT.iterdir() if p.is_file() and (p.suffix in ['.py','.md','.sbatch'] or p.name in ['DATA_PROTOCOL.json','OFFICIAL_WEIGHTS.json','LOCAL_PERCEPTUAL_WEIGHTS.json','EXPERIMENT.json','SOURCE_SHA256SUMS','BASE_SOURCE.json','SUBMISSION.json','PUBLISH.json'])]
names += ['AGENTS.md','SUBMISSION_M105.json','PIPELINE_EXIT.json','migration/ADAPTATION.json','migration/DATA_ASSET_VALIDATION.json','migration/RUNTIME_CUDA_RENDERER.json','migration/TRANSFER_COMPLETE.json','migration/MIGRATION_M105_ZH.md','migration/SWITCHOVER.json','migration/MIGRATION_SUMMARY.json']
names += [str(p.relative_to(ROOT)) for p in (ROOT/'migration').glob('*.py')]
names += ['AGENTS.md','SUBMISSION_M105.json','PIPELINE_EXIT.json','migration/ADAPTATION.json','migration/DATA_ASSET_VALIDATION.json','migration/RUNTIME_CUDA_RENDERER.json','migration/TRANSFER_COMPLETE.json','migration/MIGRATION_M105_ZH.md','migration/SWITCHOVER.json','migration/MIGRATION_SUMMARY.json']
names += [str(p.relative_to(ROOT)) for p in (ROOT/'migration').glob('*.py')]
names += ['AGENTS.md','SUBMISSION_M105.json','PIPELINE_EXIT.json','migration/ADAPTATION.json','migration/DATA_ASSET_VALIDATION.json','migration/RUNTIME_CUDA_RENDERER.json','migration/TRANSFER_COMPLETE.json','migration/MIGRATION_M105_ZH.md','migration/SWITCHOVER.json','migration/MIGRATION_SUMMARY.json']
names += [str(p.relative_to(ROOT)) for p in (ROOT/'migration').glob('*.py')]
names+=['source','validation','evaluation/data_adapter.py','evaluation/evaluate.py','evaluation/loader.py','evaluation/selected_metrics.py','evaluation/rgb_metrics.py','results','cleanup/RIA_CLEANUP.json','cleanup/RIA_CLEANUP_PLAN.json','reference/RIA_SUMMARY.json','reference/RIA_REVIEWED_RESULTS_ZH.md','reference/RIA_REVIEW.json','reference/RIA_TRAIN_COMPLETE.json','reference/LITERATURE_SHA256.json']
for v in ['U0','U1','U2','U3']:
    names += [f'run/{v}/STARTED.json',f'run/{v}/COMPLETE.json']+[f'run/{v}/COMPLETE_rank{k}.json' for k in range(8)]
entries=[]
def copy(src,dst):
    if src.is_dir():
        for p in src.iterdir():
            if p.name not in ['__pycache__','smoke','checkpoints']:copy(p,dst/p.name)
    elif src.suffix not in ['.pt','.pth','.safetensors','.npz','.so']:
        assert src.stat().st_size<25*1024**2
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);entries.append(dict(path=str(dst.relative_to(stage)),bytes=dst.stat().st_size,sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
for name in names:
    src=ROOT/name
    if src.exists():copy(src,target/name)
write(ROOT/'publication/STAGED.json',dict(files=entries,weights=False,data=False,optimizer=False,environment=False))
with tarfile.open(ROOT/'publication/ugo_reviewable.tgz','w:gz') as archive:
    for p in sorted(stage.rglob('*')):
        if p.is_file():archive.add(str(p),arcname=str(p.relative_to(stage)),recursive=False)
print('STAGED',len(entries))
