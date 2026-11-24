"""Prepare and seal all diagnostics before any scheduler submission."""
import ast,shutil,subprocess
import numpy as np
from stagea_gain.common import *
PYTHON='/space/mawb/anaconda3/envs/tokengs/bin/python'

def main():
    assert not (RUN/'configuration.json').exists(),'Refuse to replace a sealed experiment'
    cfg=read(SPECS['A2']['config']);records=read(cfg['cohort'])['records'];assert len(records)==1860
    selection=read(LOCAL/'windows.json');cases=[dict(index=i,record=r,kind='reuse16',reuse_window=wi) for wi,(i,r) in enumerate(zip(selection['indices'],selection['records']))]
    used={r['scene'].split('_')[0] for r in selection['records']};first={}
    for i,r in enumerate(records):
        room=r['scene'].split('_')[0]
        if room not in used:first.setdefault(room,(i,r))
    rooms=sorted(first);indices=np.linspace(0,len(rooms)-1,32).astype(int);assert len(set(indices))==32
    cases.extend(dict(index=first[rooms[i]][0],record=first[rooms[i]][1],kind='new32') for i in indices)
    assert len(cases)==48 and len({c['record']['scene'].split('_')[0] for c in cases})==40
    data=[read(s['evaluation']/'export_complete.json') for s in SPECS.values()];maps=[{r['name']:r for r in d['records']} for d in data]
    for name,ref in maps[0].items():
        for other in maps[1:]:
            for key in ['frame_ids','input_rgb_sha256','generation_input_rgb_sha256','GT_render_cam_view','GT_intrinsics','hashes']:assert ref[key]==other[name][key],(name,key)
    # Hash large checkpoints once before submission, again on the worker.
    for arm,s in SPECS.items():assert sha(s['checkpoint'])==s['sha256'],arm
    write(RUN/'configuration.json',dict(experiment='Frozen A0/A1/A2 epoch4 mechanism analysis',cases=cases,selection='Reuse outcome-independent16; new32 physical rooms evenly spaced from remaining room IDs, first window each; no gain selection',seed=20261124,total_gs=65536,no_training=True,GT_surface_voxel_m=.02,region_tile=32))
    source=RUN/'source';source.mkdir()
    shutil.copytree(STAGE/'A2/source/sprecon',source/'sprecon',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(STAGE/'A2/source/stagea',source/'stagea',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'stagea/local_probe.py',source/'stagea/local_probe.py')
    shutil.copytree(ROOT/'stagea_gain',source/'stagea_gain',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'tests/test_stagea_gain.py',RUN/'test_stagea_gain.py')
    logs=RUN/'logs';logs.mkdir()
    base=f'''set -euo pipefail
export STAGE_GAIN_REPO={ROOT} STAGE_GAIN_RUN={RUN}
export SP_BASE_CODE={STAGE}/A2/model_code
export PYTHONPATH={source}:/space/mawb/.tb_deps
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export TORCH_HOME=/space/mawb/.cache/torch
export TMPDIR=/tmp/mawb_token_gain_${{SLURM_JOB_ID}}
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
unset SSST_RUNTIME_CONFIG SSST_RUNTIME_CONFIG_SHA256 SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
cd {RUN}
sha256sum --check SOURCE_SHA256SUMS
'''
    commands={'gpu':f"(cd {STAGE}/A2 && sha256sum --check SOURCE_SHA256SUMS)\nsha256sum --check SOURCE_CHECKPOINT_SHA256\nexec {PYTHON} {STAGE}/A2/model_code/scripts/scannet_data_snapshot.py --manifest {cfg['dataset_snapshot_manifest']} --sha256 {cfg['dataset_snapshot_sha256']} --splits val -- {PYTHON} -m stagea_gain.gpu --run {RUN}", 'regions':f'exec {PYTHON} -m stagea_gain.regions --scope full --out {RUN}/regions_full','report':f'exec {PYTHON} -m stagea_gain.finalize'}
    for mode,cmd in commands.items():
        script=f'''#!/bin/bash
#SBATCH --job-name=TokenGain_{mode}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem={96 if mode=='gpu' else 48}G
#SBATCH --partition=3090,4090,a6000
#SBATCH --time={12 if mode=='gpu' else 6}:00:00
#SBATCH --no-requeue
#SBATCH --output={logs}/{mode}-%j.out
#SBATCH --error={logs}/{mode}-%j.err
'''+('#SBATCH --gres=gpu:1\n' if mode=='gpu' else '')+base+cmd+'\n'
        p=RUN/(mode+'.sbatch');p.write_text(script);subprocess.run(['bash','-n',str(p)],check=True)
    (RUN/'SOURCE_CHECKPOINT_SHA256').write_text(''.join(s['sha256']+'  '+str(s['checkpoint'])+'\n' for s in SPECS.values()))
    for p in source.rglob('*.py'):ast.parse(p.read_text())
    paths=sorted(p for p in source.rglob('*') if p.is_file())+[RUN/'configuration.json',RUN/'SOURCE_CHECKPOINT_SHA256',RUN/'test_stagea_gain.py']+[RUN/(m+'.sbatch') for m in commands]
    (RUN/'SOURCE_SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(RUN))+'\n' for p in paths))
    write(RUN/'PREPARED.json',dict(status='SEALED',windows=48,rooms=40,full_cohort_windows=1860,parameter_updates=0,checkpoint_sha256_verified=True,common_GT_manifest_verified=True,source_files=len(paths)))
    print('Prepared '+str(RUN))
if __name__=='__main__':main()
