"""Prepare a sealed run; submit only after CPU tests and source audit pass."""
from pathlib import Path
import argparse, ast, hashlib, json, random, shutil, subprocess
import torch
from gcad.experiment import sha,write
from gcad.data import read_context,read_supervision,scene_path
from structexp.report import architecture

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'experiments/base4_surface_constraints_20261119_v3_weakdiag8_rtx'
PY='/space/mawb/anaconda3/envs/tokengs/bin/python'


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);a=p.parse_args();run=a.run.resolve()
    assert not run.exists()
    doc=ROOT/'docs/structure_aware_token_20261121'
    arms={arm:json.loads((ROOT/'configs/structure_aware_token_20261121'/f'{arm}.json').read_text()) for arm in ('B0','B1','B2')}
    assert all(c['mode']==a and c['tokens']==1024 and c['children']==64 and c['SH_degree']==1 for a,c in arms.items())
    checkpoint_cpu=json.loads((doc/'CPU_CHECKPOINT.json').read_text());assert checkpoint_cpu['status']=='PASSED'
    base=json.loads((PARENT/'configuration.json').read_text());bcfg=json.loads((PARENT/'base4_configuration.json').read_text())
    assert sha(base['source_checkpoint'])==base['source_checkpoint_sha256']
    manifest=json.loads(Path(bcfg['manifest']).read_text());train=manifest.get('expanded_train_windows') or manifest.get('train_windows') or manifest['windows']
    formal=json.loads(Path(bcfg['cohort']).read_text())['records']
    old=json.loads((PARENT/'windows.json').read_text())['paired'];oldrooms={r['scene'].split('_')[0] for r in old}
    held=json.loads(Path('/space/mawb/ssst/group_plus/vggt_understanding_bottleneck_v1/representative128_cohort_20261014.json').read_text())['records']
    heldrooms={r['official_pair']['scene'].split('_')[0] for r in held};trainrooms={r['scene'].split('_')[0] for r in train}
    def key(x):return hashlib.sha256(('STRUCT20261121:'+x).encode()).hexdigest()
    eligible=sorted({r['scene'].split('_')[0] for r in formal}-oldrooms-heldrooms-trainrooms,key=key)
    assert len(eligible)>=8
    evaluation=[]
    for room in eligible[:8]:
        candidates=sorted([dict(r) for r in formal if r['scene'].split('_')[0]==room],key=lambda r:key(json.dumps(r,sort_keys=True)))
        assert len(candidates)>=2
        evaluation+=candidates[:2]
    chosen=[];seen=set()
    for r in sorted(train,key=lambda r:key(json.dumps(r,sort_keys=True))):
        room=r['scene'].split('_')[0]
        if room not in seen and room not in oldrooms:
            chosen.append(dict(r));seen.add(room)
        if len(chosen)==16:break
    assert len(chosen)==16 and not seen&set(eligible[:8])
    for r in chosen:r['novel']=r['novel'][:2];assert len(r['novel'])==2
    for cohort,records in [('train',chosen),('independent8',evaluation)]:
        for r in records:r.update(cohort=cohort,name=r['scene']+'_c'+'_'.join(map(str,r['context'])))
    data_root='/space/mawb/SIU3R/data/scannet'
    pins={base['source_checkpoint']:base['source_checkpoint_sha256'],bcfg['manifest']:sha(bcfg['manifest']),bcfg['cohort']:sha(bcfg['cohort'])}
    # Do not hash unrelated SAM / semantic resources as dependencies of this method.
    for item in json.loads((PARENT/'runtime_manifest.json').read_text())['files']:pins[item['path']]=item['sha256']
    for rec in chosen+evaluation:
        scene=scene_path(data_root,rec)
        read_context(data_root,rec)
        paths=[scene/'intrinsic.txt']+[scene/'color'/f'{i}.jpg' for i in rec['context']]
        if rec['cohort']=='train':
            sup=read_supervision(data_root,rec,False);assert 'depth_m' not in sup
            paths += [scene/'color'/f'{i}.jpg' for i in rec['novel']]
            paths += [scene/'extrinsic'/f'{i}.txt' for i in rec['context']+rec['novel']]
        for path in paths:pins[str(path)]=sha(path)
        for i in rec['context']+rec['novel']:
            assert (scene/'color'/f'{i}.jpg').is_file() and (scene/'extrinsic'/f'{i}.txt').is_file()
            if rec['cohort']!='train':assert (scene/'depth'/f'{i}.png').is_file()
    for path,h in pins.items():assert sha(path)==h,path
    test=subprocess.run([PY,'-m','pytest','-q','tests/test_structured_token.py'],cwd=ROOT,text=True,capture_output=True)
    (doc/'LOGS/CPU_TESTS.txt').write_text(test.stdout+test.stderr);assert test.returncode==0,test.stdout+test.stderr
    run.mkdir(parents=True)
    shutil.copytree(PARENT/'model_code',run/'model_code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for package in ('structexp','gcad'):
        shutil.copytree(ROOT/package,run/'source'/package,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'tests/test_structured_token.py',run/'source/test_structured_token.py')
    shutil.copy2(PARENT/'base4_configuration.json',run/'base4_configuration.json')
    for name in ('FIGURES','CHECKPOINTS','LOGS'):(run/name).mkdir()
    shutil.copytree(ROOT/'configs/structure_aware_token_20261121',run/'configs')
    rng=random.Random(31415);order=[];steps=2000
    while len(order)<steps:
        indices=list(range(16));rng.shuffle(indices);order+=indices
    cfg=dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        checkpoint=base['source_checkpoint'],pins=pins,data_root=data_root,report_directory=str(doc),train=chosen,evaluation=evaluation,arms=arms,
        steps=steps,eval_every=250,overfit_steps=12,seed=31415,rank=64,lr=1e-4,warmup=100,batch_size=1,order=order[:steps],
        loss='L1 + .2 SSIM loss + .05 LPIPS; RGB only',CPU_tests=test.stdout,
        freeze='VGGT, FPS, entire encoder/memory projection/eye mixing and RGB-Plucker embeddings cached once',
        trainable='12 geometry blocks, anchor_content/visual, learned spatial tokens, geometry head, 6 appearance blocks, color tokens and SH/opacity head, new support/control MLP',
        final_count=65536,SH_degree=1,Stage_C='not submitted; requires paired seed and unused-scene confirmation first')
    write(run/'configuration.json',cfg)
    architecture(doc/'FIGURES/Figure1_method.png');shutil.copy2(doc/'FIGURES/Figure1_method.png',run/'FIGURES/Figure1_method.png')
    for file in (run/'source').rglob('*.py'):ast.parse(file.read_text())
    source={str(f.relative_to(run)):sha(f) for folder in ('source','model_code','configs') for f in (run/folder).rglob('*') if f.is_file()}
    source.update({'configuration.json':sha(run/'configuration.json'),'base4_configuration.json':sha(run/'base4_configuration.json')})
    write(run/'SOURCE_MANIFEST.json',source)
    script=f'''#!/bin/bash
#SBATCH --job-name=StructToken_B012
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --partition=a6000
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
exec {PY} -m structexp.experiment --run {run}
'''
    (run/'run.sbatch').write_text(script);subprocess.run(['bash','-n',str(run/'run.sbatch')],check=True)
    validation=dict(CPU='PASSED',tests=test.stdout,checkpoint_strict_CPU=checkpoint_cpu,GPU='PENDING',real_checkpoint_forward_backward='PENDING',
        no_leakage=dict(physical_train_rooms=sorted(seen),independent_rooms=eligible[:8],overlap=False,
                       model_inputs='Context RGB/K and their frozen predicted features/geometry only',training_depth=False))
    write(doc/'VALIDATION.json',validation);write(run/'CPU_PREFLIGHT.json',validation)
    write(doc/'MANIFEST.json',dict(status='PREPARED',run=str(run),branch='research/structure-aware-token-20261121',
        git_commit=cfg['git_commit'],checkpoint_sha256=base['source_checkpoint_sha256'],source_manifest_sha256=sha(run/'SOURCE_MANIFEST.json'),
        steps_per_arm=steps,configuration=str(run/'configuration.json')))
    for name,header in [('MODEL_COMPARISON.csv','arm,psnr,ssim,lpips,depth_mae_m,depth_rmse_m,context_psnr'),
                        ('TRAINING_CURVES.csv','arm,step,loss,l1,ssim_loss,lpips,seconds'),
                        ('PER_ROOM_RESULTS.csv','arm,room,split,psnr,ssim,lpips,depth_mae_m,depth_rmse_m')]:
        (doc/name).write_text(header+'\n')
    print(json.dumps(dict(status='PREPARED',run=str(run),steps_each=steps,pins=len(pins),source_files=len(source))),flush=True)


if __name__=='__main__':main()
