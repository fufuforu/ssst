import hashlib,json,os,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
source=root.parent/'object_tracking_baselinecoverage_1024_20261128'
assert not (root/'SUBMITTED.json').exists()
(root/'config.json').write_text((source/'config.json').read_text())
(root/'runtime').mkdir(exist_ok=True)
for target,origin in [(root/'runtime/portable',source/'runtime/portable'),(root/'asset_verification',source/'asset_verification')]:
    if not target.exists():target.symlink_to(origin,target_is_directory=True)
manifest=json.loads((source/'sequence_manifest.json').read_text())
selected=[];seen=set()
for record in manifest['records']:
    if record['split']!='train' or record['scene'] in seen:continue
    seen.add(record['scene']);scene=Path(record['scene_root'])
    candidates=sorted(int(p.stem) for p in (scene/'color').glob('*.jpg'))
    if len(candidates)<511:continue
    stride=max(1,len(candidates)//600);frames=[];rejected=[]
    for fid in candidates[::stride]:
        try:
            for folder,ext in [('color','jpg'),('depth','png'),('panoptic','png')]:
                with Image.open(scene/folder/f'{fid}.{ext}') as im:
                    if im.size!=(256,256):raise ValueError('invalid image size')
                    im.load()
            camera=np.loadtxt(scene/'extrinsic'/f'{fid}.txt')
            if camera.shape!=(4,4) or not np.isfinite(camera).all():raise ValueError('bad pose')
            frames.append(fid)
        except Exception as error:rejected.append(dict(frame=fid,reason=str(error)))
    if len(frames)<511:continue
    frames=[frames[i] for i in np.linspace(0,len(frames)-1,511).astype(int)]
    selected.append(dict(scene=record['scene'],scene_root=str(scene),frames=frames,
                         rejected_frames=rejected,source='full SIU3R processed scene; chronologically distributed valid frames'))
    if len(selected)==2:break
assert len(selected)==2
(root/'sequences.json').write_text(json.dumps(selected,indent=2)+'\n')
(root/'logs').mkdir(exist_ok=True)
script=f'''#!/bin/bash
#SBATCH --job-name=TokenScene_view_capacity
#SBATCH --partition=a6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=48:00:00
#SBATCH --output={root}/logs/capacity-%j.out
#SBATCH --error={root}/logs/capacity-%j.err
set -euo pipefail
cd {root}
export PYTHONPATH={root}:/space/mawb/.tb_deps
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export TORCH_HOME=/space/mawb/.cache/torch
export TMPDIR={root}/runtime/job_${{SLURM_JOB_ID}}/tmp
export XDG_CACHE_HOME={root}/runtime/job_${{SLURM_JOB_ID}}/cache
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl
export CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
sha256sum --check SOURCE_SHA256SUMS
exec /usr/bin/env -u PYTHONHOME -u LD_LIBRARY_PATH /usr/bin/python3 {root}/node_runtime.py --root {root} -- {root}/capacity.py --root {root}
'''
(root/'capacity.sbatch').write_text(script)
subprocess.run(['bash','-n',str(root/'capacity.sbatch')],check=True)
files=[*root.glob('b2/*.py'),*root.glob('streaming_v1/*.py'),root/'capacity.py',root/'node_runtime.py',
       root/'config.json',root/'sequences.json',root/'capacity.sbatch']
(root/'SOURCE_SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(root))+'\n' for p in sorted(files)))
print(json.dumps(dict(status='PREPARED',scenes=[r['scene'] for r in selected],frames_each=511,
                     train_ceiling=32,inference_ceiling=256),indent=2),flush=True)
