"""Seal one bounded GPU job, preserving Stage A and the global training nodes."""
import argparse,json,shutil,hashlib,subprocess
from pathlib import Path
from stagea2.analyze import readcsv,write

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();repo=Path(__file__).resolve().parents[1];run=root/'controls_v1';run.mkdir(exist_ok=False)
    cpu=root/'cpu_v1';rows=readcsv(cpu/'TOKEN_METRICS_AND_GAINS_62.csv');targets=[]
    for i,room in enumerate(sorted({r['room'] for r in rows})):
        rr=[r for r in rows if r['room']==room]
        # Selection explicitly ignores all intervention outcomes.
        r=max(rr,key=lambda r:float(r['structural_proxy'])) if i%2==0 else max(rr,key=lambda r:float(r['coverage_gap_proxy'])-float(r['structural_proxy']))
        targets.append({k:r[k] for k in ['id','room','structural_proxy','coverage_gap_proxy','baseline_rgb_mse']})
    source=repo/'experiments/stage_a_20261123_v1/local_counterfactual_v3_stable_alpha';original=json.loads((source/'configuration.json').read_text())
    write(run/'run_config.json',dict(stage_a_source=str(source),cpu_analysis=str(cpu),targets=targets,selection='one per room, alternating maximum structural proxy and maximum coverage_gap_proxy minus structural_proxy; outcomes unused; exploratory selected cohort, not independent confirmation',steps=[0,16,64],lr=.01,seed=20261123,checkpoint=original['evaluation_checkpoint'],checkpoint_sha256=original['checkpoint_sha256'],excluded_nodes=['3dimage-12','3dimage-13'],known_limitations=['Matched scalar count5568; differing latent and residual function spaces','Copied final features; no reaggregation or decoder interaction replay','New96 alpha-split preserves only pointwise composition idealization, not rasterized footprint','Reallocation shifts toward predicted surface; geometry truth unverified','Single adaptation seed, 8 selected Tokens; no broad H1/H2 confirmation']))
    (run/'source').mkdir();shutil.copytree(repo/'stagea2',run/'source/stagea2',ignore=shutil.ignore_patterns('__pycache__'));shutil.copytree(source/'source/stagea',run/'source/stagea',ignore=shutil.ignore_patterns('__pycache__'));shutil.copytree(source/'source/sprecon',run/'source/sprecon',ignore=shutil.ignore_patterns('__pycache__'))
    (run/'tests').mkdir();shutil.copy2(repo/'tests/test_stage_a2.py',run/'tests/test_stage_a2.py');(run/'logs').mkdir()
    py='/space/mawb/anaconda3/envs/tokengs/bin/python'
    script=f'''#!/bin/bash
#SBATCH --job-name=StageA2_structure_controls
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --partition=3090,4090,a6000
#SBATCH --gres=gpu:1
#SBATCH --exclude=3dimage-12,3dimage-13
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output={run}/logs/%j.out
#SBATCH --error={run}/logs/%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCH_HOME=/space/mawb/.cache/torch
export SP_BASE_CODE={source}/model_code
export PYTHONPATH={run}/source:/space/mawb/.tb_deps
export GSPLAT_PRECOMPILED_SO=/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so
export RG_SUPERVISED=6,12
export TMPDIR=/tmp/mawb_stageA2_${{SLURM_JOB_ID}}
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
unset SSST_RUNTIME_CONFIG SSST_LOCAL_CODE SSST_RUNTIME_CODE_SHA RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
cd {run}
sha256sum --check SOURCE_SHA256SUMS
sha256sum --check CHECKPOINT_SHA256
(cd {source} && sha256sum --check SOURCE_SHA256SUMS)
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv > GPU_ALLOCATION.csv
{py} {source}/model_code/scripts/scannet_data_snapshot.py --manifest {original['dataset_snapshot_manifest']} --sha256 {original['dataset_snapshot_sha256']} --splits val -- {py} -m stagea2.run_controls --run {run}
'''
    (run/'run.sbatch').write_text(script);subprocess.run(['bash','-n',str(run/'run.sbatch')],check=True)
    (run/'CHECKPOINT_SHA256').write_text(original['checkpoint_sha256']+'  '+original['evaluation_checkpoint']+'\n')
    paths=sorted([*run.joinpath('source').rglob('*.py'),*run.joinpath('tests').glob('*.py'),run/'run.sbatch',run/'run_config.json',run/'CHECKPOINT_SHA256'])
    (run/'SOURCE_SHA256SUMS').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(run))+'\n' for f in paths))
    write(run/'PREPARED.json',dict(status='SEALED_NOT_SUBMITTED',gpu_full_model_forward='UNVERIFIED',cpu_tests=str(root/'tests_v2.log'),source_mutation=False))
    print(run)
if __name__=='__main__':main()
