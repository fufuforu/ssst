"""Seal authorized 4-epoch experiment, with no historical mutation or trained decoder transfer."""
from pathlib import Path
import argparse,ast,hashlib,json,os,shutil,subprocess
from sprecon.build_train import generate

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/qpanchor1_instok_numericfix_20261102_v4'
PY='/space/mawb/anaconda3/envs/tokengs/bin/python'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def write(p,d):Path(p).write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run.resolve()
    assert not run.exists(),'Never overwrite an existing experiment'
    doc=ROOT/'docs/superpoint_token_reconstruction_20261121'
    result=subprocess.run([PY,'-m','pytest','-q','tests/test_sprecon.py'],cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='2'),text=True,capture_output=True)
    (doc/'LOGS/CPU_TESTS.log').write_text(result.stdout+result.stderr);assert result.returncode==0,result.stdout+result.stderr
    cfg=json.loads((BASE/'adapted/configuration.json').read_text())
    completed=json.loads((BASE/'adapted/train/TRAINING_COMPLETE.json').read_text())
    assert completed['updates']==4172 and completed['progress']['epoch']==4
    baseline=BASE/'adapted/train/checkpoint_final_live.pt'
    baseline_sha=sha(baseline);assert baseline_sha=='b94408a7289dbaf0c490490411c3881fbbc26dde50075b26c8368425c03036fa'
    assert sha(cfg['source_checkpoint'])==cfg['source_sha256']
    assert sha(cfg['manifest'])==cfg['manifest_sha256'] and sha(cfg['cohort'])==cfg['cohort_sha256']
    for pin in cfg['pinned_files']:assert sha(pin['path'])==pin['sha256'],pin['path']
    run.mkdir(parents=True);code=run/'model_code';source=run/'source'
    # Copy executable source, not model/data payloads or unrelated histories.
    for package in ('scripts','tokengs','native_scannet','third_party'):
        origin=BASE/'code'/package
        for directory,dirs,files in os.walk(origin):
            dirs[:]=[d for d in dirs if d not in ('__pycache__','.git','.pytest_cache')]
            for name in files:
                file=Path(directory)/name
                if file.suffix in ('.py','.json','.yaml','.yml','.txt','.md') or name=='LICENSE':
                    dst=code/file.relative_to(BASE/'code');dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,dst)
    for package in ('sprecon','gcad'):
        shutil.copytree(ROOT/package,source/package,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'tests/test_sprecon.py',source/'test_sprecon.py')
    generate(BASE/'code/scripts/train_qp_anchor_instok_adapt.py',source/'sprecon/train.py')
    # Launch-time integrity is the full source SHA manifest; original git identity is retained as provenance.
    method_sha=hashlib.sha256(''.join(str(f.relative_to(source))+sha(f) for f in sorted(source.rglob('*.py'))).encode()).hexdigest()
    for arm in ('B0','B1','B2'):
        (run/arm).mkdir();(run/arm/'evaluation').mkdir()
        current=dict(cfg,arm=arm,run_root=str(run/arm),code_snapshot=str(code),report_directory=str(doc),
            base_code_sha=cfg['code_sha'],method_package_sha256=method_sha,new_method='superpoint_local_support',seed=42,
            evaluation_checkpoint=str(baseline if arm=='B0' else run/arm/'train/checkpoint_final_live.pt'),
            smoke_offsets=[0,1,2,1391,4171],historical_B0_sha256=baseline_sha,
            reconstruction_initialization='original native seed42 construction; ZERO understanding only; no trained decoder')
        # Required update probes include actual geometry-aware aggregation and the support scoring branch.
        if arm!='B0':
            required=['sp_initializer.input.1.weight','sp_initializer.pool.point_encoder.layers.0.0.weight',
                'sp_initializer.pool.local_shape.0.weight','sp_initializer.pool.point_weight.0.weight',
                'sp_initializer.pool.position.0.weight','sp_initializer.projection.weight']
            if arm=='B2':required+=['sp_centers.query.1.weight','sp_centers.key.weight','sp_centers.structure.weight']
            current['required_update_parameters']=cfg['required_update_parameters']+['core.reconstruction.'+n for n in required]
            for name in ('smoke','train','tensorboard','smoke_tensorboard'):(run/arm/name).mkdir()
        write(run/arm/'configuration.json',current)
    for f in source.rglob('*.py'):ast.parse(f.read_text())
    manifest={str(f.relative_to(run)):sha(f) for folder in (source,code) for f in folder.rglob('*') if f.is_file()}
    for arm in ('B0','B1','B2'):manifest[f'{arm}/configuration.json']=sha(run/arm/'configuration.json')
    write(run/'SOURCE_MANIFEST.json',manifest)
    pins={str(baseline):baseline_sha,cfg['source_checkpoint']:cfg['source_sha256'],cfg['manifest']:cfg['manifest_sha256'],cfg['cohort']:cfg['cohort_sha256']}
    pins.update({x['path']:x['sha256'] for x in cfg['pinned_files']});write(run/'PINS.json',pins)
    bootstrap='''from pathlib import Path
import hashlib,json,sys
r=Path(sys.argv[1])
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
for p,h in json.loads((r/'SOURCE_MANIFEST.json').read_text()).items():assert sha(r/p)==h,p
for p,h in json.loads((r/'PINS.json').read_text()).items():assert sha(p)==h,p
print('Source and assets verified',flush=True)
'''
    (run/'verify.py').write_text(bootstrap)
    pipeline=f'''#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCH_HOME=/space/mawb/.cache/torch
export SP_BASE_CODE={code}
export PYTHONPATH={source}:/space/mawb/.tb_deps
export GSPLAT_PRECOMPILED_SO={cfg['renderer']}
export RG_SUPERVISED=6,12
export TMPDIR=/tmp/mawb_sprecon_${{SLURM_JOB_ID}}
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
unset SSST_RUNTIME_CONFIG SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
cd {source}
trap 'rc=$?; {PY} -m sprecon.failure {run} "$rc"' ERR
{PY} {run}/verify.py {run}
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.evaluate --run {run} --arm B0
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {run}/B1 --smoke
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {run}/B2 --smoke
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {run}/B1
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.evaluate --run {run} --arm B1
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {run}/B2
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.evaluate --run {run} --arm B2
{PY} -m sprecon.report --run {run}
'''
    (run/'pipeline.sh').write_text(pipeline)
    sbatch=f'''#!/bin/bash
#SBATCH --job-name=SPToken_B1B2_fresh4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=2-00:00:00
#SBATCH --partition=a6000
#SBATCH --gres=gpu:8
#SBATCH --no-requeue
#SBATCH --output={doc}/LOGS/pipeline-%j.out
#SBATCH --error={doc}/LOGS/pipeline-%j.err
set -euo pipefail
cd {source}
export PYTHONPATH={source}:{code}
exec {PY} {code}/scripts/scannet_data_snapshot.py --manifest {cfg['dataset_snapshot_manifest']} --sha256 {cfg['dataset_snapshot_sha256']} --splits train val -- bash {run}/pipeline.sh
'''
    (run/'run.sbatch').write_text(sbatch)
    subprocess.run(['bash','-n',str(run/'pipeline.sh')],check=True);subprocess.run(['bash','-n',str(run/'run.sbatch')],check=True)
    for name in ('pipeline.sh','run.sbatch','verify.py','PINS.json'):manifest[name]=sha(run/name)
    write(run/'SOURCE_MANIFEST.json',manifest)
    identity=dict(status='PREPARED_NOT_SUBMITTED',run=str(run),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        historical_B0=dict(checkpoint=str(baseline),sha256=baseline_sha,git_commit=cfg['code_sha'],epochs=4,updates=4172),
        frozen_omega=dict(pre_adaptation=cfg['pre_adaptation'],receipt=cfg['adaptation_receipt']),source_manifest_sha256=sha(run/'SOURCE_MANIFEST.json'),
        reconstruction_seed=42,sampler_seed=31415,epochs=4,updates_per_new_arm=4172,tokens=1024,gaussians=65536,
        config_paths={arm:str(run/arm/'configuration.json') for arm in ('B0','B1','B2')},CPU_tests=result.stdout,
        dependencies='B0 unified evaluation -> B1 smoke -> B2 smoke -> B1 fresh4/eval -> B2 fresh4/eval -> report',
        GPU_forward_backward='PENDING',runtime_source_includes_uncommitted_local_code=True)
    write(doc/'MANIFEST.json',identity);write(run/'PREPARED.json',identity)
    print(json.dumps(dict(run=str(run),status=identity['status'],source_files=len(manifest),CPU=result.stdout)),flush=True)

if __name__=='__main__':main()
