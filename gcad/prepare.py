"""CPU preflight, source sealing and experiment preparation; never submits jobs."""
from pathlib import Path
import argparse, ast, csv, hashlib, json, random, shutil, subprocess
import torch
from gcad.data import read_context,read_supervision,scene_path
from gcad.experiment import sha,write,csvwrite
from gcad.figures import architecture
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'experiments/base4_surface_constraints_20261119_v3_weakdiag8_rtx'
DOC=ROOT/'docs/gaussian_conditioned_appearance_20261121'
PY='/space/mawb/anaconda3/envs/tokengs/bin/python'


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run.resolve()
    assert not run.exists()
    base=json.loads((PARENT/'configuration.json').read_text());cfg0=json.loads((PARENT/'base4_configuration.json').read_text())
    assert sha(base['source_checkpoint'])==base['source_checkpoint_sha256']
    manifest=json.loads(Path(cfg0['manifest']).read_text());train=manifest.get('expanded_train_windows') or manifest.get('train_windows') or manifest['windows']
    formal=json.loads(Path(cfg0['cohort']).read_text())['records']
    old=json.loads((PARENT/'windows.json').read_text())['paired'];oldrooms={r['scene'].split('_')[0] for r in old}
    held=json.loads(Path('/space/mawb/ssst/group_plus/vggt_understanding_bottleneck_v1/representative128_cohort_20261014.json').read_text())['records']
    heldrooms={r['official_pair']['scene'].split('_')[0] for r in held}
    trainrooms={r['scene'].split('_')[0] for r in train}
    def key(x):return hashlib.sha256(('GCAD20261121:'+x).encode()).hexdigest()
    eligible=sorted({r['scene'].split('_')[0] for r in formal}-oldrooms-heldrooms-trainrooms,key=key)
    assert len(eligible)>=8
    new=[]
    for rm in eligible[:8]:
        candidates=sorted([r for r in formal if r['scene'].split('_')[0]==rm],key=lambda r:key(json.dumps(r,sort_keys=True)))
        assert len(candidates)>=2
        new+=candidates[:2]
    chosen=[];seen=set()
    for r in sorted(train,key=lambda r:key(json.dumps(r,sort_keys=True))):
        room=r['scene'].split('_')[0]
        if room not in seen and room not in oldrooms and room not in eligible[:8]:chosen.append(dict(r));seen.add(room)
        if len(chosen)==16:break
    assert len(chosen)==16
    for r in chosen:r['novel']=r['novel'][:2];assert len(r['novel'])==2
    groups=[('train',chosen),('legacy8',old),('independent8',new)]
    for cohort,records in groups:
        for r in records:
            r['cohort']=cohort;r['name']=r['scene']+'_c'+'_'.join(map(str,r['context']))
    root='/space/mawb/SIU3R/data/scannet'
    # Minimal reader parity against already fixed old provider inputs.
    parity=[]
    for r in old:
        c=read_context(root,r);ref=torch.load(PARENT/'inputs'/r['name']/'context_loss.pt',map_location='cpu',weights_only=False)
        assert torch.equal(c['rgb'],ref['rgb']) and torch.equal(c['intrinsics'],ref['intrinsics'])
        gt=read_supervision(root,r,True)
        import numpy as np
        saved=np.load(PARENT/'evaluation_inputs'/f'{r["name"]}.npz')
        torch.testing.assert_close(gt['cameras'][0],torch.from_numpy(saved['cameras']),atol=1e-6,rtol=1e-6)
        assert torch.equal(gt['rgb'][0],torch.from_numpy(saved['rgb']))
        assert torch.equal(gt['depth_m'][0,:,0],torch.from_numpy(saved['gt_depth_m']))
        parity.append(dict(window=r['name'],RGB_K_exact=True,cameras_allclose=True,depth_exact=True))
    for _,records in groups:
        for r in records:
            scene=scene_path(root,r)
            for frame in r['context']+r['novel']:
                assert (scene/'color'/f'{frame}.jpg').is_file() and (scene/'extrinsic'/f'{frame}.txt').is_file()
            # Open only Context during preparation of independent scenes.
            read_context(root,r)
    tests=subprocess.run([PY,'-m','pytest','-q',str(ROOT/'tests/test_gcad.py')],cwd=ROOT,capture_output=True,text=True)
    assert tests.returncode==0,tests.stdout+tests.stderr
    run.mkdir(parents=True)
    shutil.copytree(PARENT/'model_code',run/'model_code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(ROOT/'gcad',run/'source/gcad',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'tests/test_gcad.py',run/'source/test_gcad.py')
    for d in ('FIGURES','CHECKPOINTS','LOGS'):(run/d).mkdir()
    shutil.copy2(PARENT/'base4_configuration.json',run/'base4_configuration.json')
    steps=200;order=[];rng=random.Random(31415)
    while len(order)<steps:
        indices=list(range(16));rng.shuffle(indices);order.extend(indices)
    pins={base['source_checkpoint']:base['source_checkpoint_sha256'],cfg0['manifest']:sha(cfg0['manifest']),cfg0['cohort']:sha(cfg0['cohort'])}
    for r in json.loads((PARENT/'runtime_manifest.json').read_text())['files']:pins[r['path']]=r['sha256']
    cfg=dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),checkpoint=base['source_checkpoint'],pins=pins,
        data_root=root,report_directory=str(DOC),legacy_inputs=str(PARENT/'inputs'),train=chosen,evaluation=old+new,steps=steps,seed=31415,rank=64,
        lr=1e-4,warmup=10,batch_size=1,effective_batch_size=1,order=order[:steps],loss='L1 + .2 SSIM loss + .05 LPIPS; RGB only; fresh4 terminal photometric weights',
        freeze='VGGT, anchor initialization, geometry decoder/head, RGB/Plucker patch embedding',
        trainable='appearance memory LN/KV, learned parent appearance tokens, 6 post decoder blocks, original SH/opacity head, optional adapter',
        independent_selection='hash-sorted physical rooms outside train, legacy8 and representative128; locked before any GCAD results',
        B3='deferred until B2 clearly improves B0 and B1; not submitted',end_to_end='not submitted',seeds=1)
    write(run/'configuration.json',cfg);write(run/'CPU_PREFLIGHT.json',dict(status='PASSED',tests=tests.stdout,reader_parity=parity,CUDA_available_on_login=torch.cuda.is_available(),GPU_forward_backward='PENDING'))
    (DOC/'LOGS/CPU_TESTS.txt').write_text(tests.stdout+tests.stderr)
    architecture(DOC/'FIGURES/Figure1_architecture.png')
    for pp in (run/'source').rglob('*.py'):ast.parse(pp.read_text())
    code={str(pp.relative_to(run)):sha(pp) for folder in ('source','model_code') for pp in sorted((run/folder).rglob('*')) if pp.is_file()}
    code['configuration.json']=sha(run/'configuration.json');code['base4_configuration.json']=sha(run/'base4_configuration.json')
    write(run/'SOURCE_MANIFEST.json',code)
    script=f'''#!/bin/bash
#SBATCH --job-name=GCAD_B012
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --partition=3090,4090,a6000
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --chdir={run}/source
#SBATCH --output={run}/LOGS/job-%j.out
#SBATCH --error={run}/LOGS/job-%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 TORCH_HOME=/space/mawb/.cache/torch
export TMPDIR={run}/runtime/${{SLURM_JOB_ID}}
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
unset SSST_RUNTIME_CONFIG SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA SSST_RUNTIME_CANONICAL_SAM_MANIFEST
unset SSST_SCANNET_LOCAL_ROOT SSST_SCANNET_SNAPSHOT_SHA256
while IFS= read -r task_var; do unset "$task_var"; done < <(compgen -A variable RG_ || true)
exec {PY} -m gcad.experiment --run {run}
'''
    (run/'run.sbatch').write_text(script);subprocess.run(['bash','-n',str(run/'run.sbatch')],check=True)
    write(DOC/'VALIDATION.json',dict(CPU='PASSED',tests=tests.stdout,GPU='PENDING',reader_parity=parity))
    write(DOC/'MANIFEST.json',dict(run=str(run),configuration=str(run/'configuration.json'),git_commit=cfg['git_commit'],checkpoint_sha256=base['source_checkpoint_sha256'],source_manifest=str(run/'SOURCE_MANIFEST.json'),status='PREPARED'))
    for filename,header in [('MODEL_COMPARISON.csv','arm,cohort,psnr,ssim,lpips,l1,depth_mae_m,context_psnr'),('PER_VIEW_RESULTS.csv','arm,cohort,window,room,view,split,psnr,ssim,lpips,l1,depth_mae_m'),('PER_WINDOW_RESULTS.csv','arm,cohort,window,room,split,psnr,ssim,lpips,l1,depth_mae_m'),('PER_ROOM_RESULTS.csv','arm,cohort,room,split,psnr,ssim,lpips,l1,depth_mae_m'),('TRAINING_CURVES.csv','arm,step,window,lr,loss,l1,ssim_loss,lpips,seconds'),('EFFICIENCY_COMPARISON.csv','arm,appearance_inference_seconds,parameters,adapter_parameters,train_seconds,peak_train_bytes')]:
        (DOC/filename).write_text(header+'\n')
    print(json.dumps(dict(status='PREPARED',run=str(run),steps=steps,train=16,evaluation=32)),flush=True)

if __name__=='__main__':main()
