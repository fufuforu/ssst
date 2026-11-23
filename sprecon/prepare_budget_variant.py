"""Prepare ONE independent fresh4 B1 4096x8 run; no checkpoint transfer."""
from pathlib import Path
import ast,hashlib,json,shutil,subprocess
from sprecon.budget_variant import patch_baseline,trainer,exporter,budget
ROOT=Path(__file__).resolve().parents[1];PY='/space/mawb/anaconda3/envs/tokengs/bin/python'
PARENT=ROOT/'experiments/superpoint_token_reconstruction_20261121_v1'
RUN=ROOT/'experiments/superpoint_b1_4096x8_20261123_v1'
DOC=ROOT/'docs/superpoint_b1_4096x8_20261123'

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

def main():
    assert not RUN.exists(),'Never overwrite an experiment';RUN.mkdir();DOC.mkdir(exist_ok=True);(DOC/'LOGS').mkdir(exist_ok=True)
    source=RUN/'source';shutil.copytree(PARENT/'source/sprecon',source/'sprecon',ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['model.py','allocation.py','validation.py','numeric_head.py','budget_variant.py','budget_report.py','siu3r_protocol.py']:
        shutil.copy2(ROOT/'sprecon'/name,source/'sprecon'/name)
    shutil.copy2(ROOT/'experiments/superpoint_surface_components_20261122_v2/source/sprecon/sam_cache_parity.py',source/'sprecon/sam_cache_parity.py')
    (source/'sprecon/train.py').write_text(trainer((PARENT/'source/sprecon/train.py').read_text()))
    code=RUN/'model_code';shutil.copytree(PARENT/'model_code',code,ignore=shutil.ignore_patterns('__pycache__'))
    edits=patch_baseline(code)
    arm=RUN/'B1';arm.mkdir()
    for folder in ['train','smoke','tensorboard','smoke_tensorboard','LOGS']:(arm/folder).mkdir()
    # A self-contained copy of the immutable SHA manifest; payload remains read-only shared.
    pin=ROOT/'experiments/superpoint_surface_components_20261122_v2/SAM_CACHE_SHA256.json';assert digest(pin)=='e2d97b7c6bf45c3488114129f68f109a69db2b5f1926968fbaa7ce7f487810de';shutil.copy2(pin,RUN/pin.name)
    cfg=json.loads((PARENT/'B1_numericfix_v2/configuration.json').read_text())
    for key in ['replay_source','replay_first_updates','numeric_repair','parent_method_package_sha256','numeric_fix_git_commit']:cfg.pop(key,None)
    cfg.update(recipe='B1_superpoint_4096x8_fresh4_20261123_v1',arm='B1',experiment_id='B1_4096x8',architecture='SPTOKEN_B1_4096X8_FRESH4_V1',run_root=str(arm),training_root=str(arm/'train'),evaluation_checkpoint=str(arm/'train/checkpoint_final_live.pt'),code_snapshot=str(code),report_directory=str(DOC),artifact_root=str(RUN),token_count=4096,children_per_token=8,num_gaussians=32768,seed=42,
        tensorboard_alias='SPToken_B1_4096x8_fresh4',new_method='B1_superpoint_initialization_4096_tokens_8_children',
        sam_cache_manifest=str(RUN/pin.name),sam_cache_manifest_sha256=digest(RUN/pin.name),
        required_budget_native_options=dict(num_gs_tokens=4096,num_gaussians_per_token=8),
        geometry_initialization='Same B1 Superpoint geometry-aware initialization and local FPS; 4096 exact sqrt-count allocation; same sixth-neighbor anchor radius',
        position_activation='B1 free anchor+radius*raw offset; native scale/rotation preserved; discarded expm1 graph excluded from first step',
        model_changes=['4096 spatial tokens instead of1024','8 children per token instead of64','32768 GS instead of65536','native appearance/geometry heads built fresh at new output width','semantic child regrouping uses actual8 children; first8 of unchanged64 ZERO semantic Child embeddings'],
        experimental_changes=['token and totalGS budgets both change; not a fixed-GS pure token ablation'],
        comparison_caveat='B1_4096x8 uses 4x spatial tokens and half total Gaussians vs B1_1024x64; no attribution to token count alone. Same frozen adapted VGGT, fresh decoder seed42 and ZERO understanding; no trained B0/B1/B2/B3 decoder loaded. Parameter shapes/RNG consumption differ with the budget.',
        numeric_repair='Established parity-preserving shape-only native activation from initialization; no replay requirement',
        checkpoint_policy='Rolling model+optimizer+per-rank RNG at100/every250/epochs; final live weights scored',
        reference_report=str(ROOT/'docs/superpoint_surface_components_20261122'),reference_B1_run=str(PARENT/'B1_numericfix_v2'),
        source_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    cfg['options']=dict(cfg['options'],num_gs_tokens=4096,num_gaussians_per_token=8)
    # Old parameter totals refer to a different model shape; actual trainer records its new count.
    for k in ['total_task_parameters','native_parameters','reconstruction_parameters','understanding_parameters']:cfg.pop(k,None)
    assert budget(cfg)==(4096,8)
    cfg['method_package_sha256']=hashlib.sha256(''.join(str(f.relative_to(source))+digest(f) for f in sorted(source.rglob('*.py'))).encode()).hexdigest()
    write(arm/'configuration.json',cfg)
    stage=RUN/'siu3r_protocol';stage.mkdir()
    src=ROOT/'experiments/superpoint_surface_components_20261122_v2/siu3r_protocol/export_original.py'
    # Reuse canonical-cache repaired exporter; remove B3-only capture if present.
    text=src.read_text();block="            if i<4:\n                torch.save({k:v.detach().cpu() for k,v in model.core.reconstruction.sp_centers.last.items()},root/f'SURFACE_FINAL_{i:04d}.pt')\n";assert block in text;text=text.replace(block,'')
    (stage/'export_original.py').write_text(exporter(text));shutil.copy2(ROOT/'sprecon/siu3r_protocol.py',stage/'siu3r_protocol.py')
    comparison=RUN/'tensorboard_comparison';comparison.mkdir();write(comparison/'CONFIGURATION.json',dict(paths={'B1':str(arm/'tensorboard')},aliases={cfg['tensorboard_alias']:str(arm/'tensorboard')},epoch4_step=4172))
    common=(PARENT/'pipeline.sh').read_text().split("trap 'rc=$?;",1)[0]
    common=common.replace(f'export SP_BASE_CODE={PARENT}/model_code',f'export SP_BASE_CODE={code}').replace(f'export PYTHONPATH={PARENT}/source:/space/mawb/.tb_deps',f'export PYTHONPATH={source}:/space/mawb/.tb_deps').replace(f'cd {PARENT}/source',f'cd {source}')
    check=f'cd {RUN}\nsha256sum --check SOURCE_SHA256SUMS\n'
    body=common+check+f'''trap 'rc=$?; {PY} -m sprecon.failure {arm} "$rc"' ERR
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {arm} --smoke
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {arm}
'''
    (RUN/'train.sh').write_text(body)
    snapshot=f"{PY} {code}/scripts/scannet_data_snapshot.py --manifest {cfg['dataset_snapshot_manifest']} --sha256 {cfg['dataset_snapshot_sha256']}"
    commands={'train':snapshot+f' --splits train val -- bash {RUN}/train.sh','export':snapshot+f' --splits val -- {PY} {stage}/siu3r_protocol.py --run {RUN} --stage export --arm B1 --source {stage}','score':f'{PY} {stage}/siu3r_protocol.py --run {RUN} --stage score --arm B1 --source {stage}','report':f'{PY} -m sprecon.budget_report --run {RUN}'}
    for mode,command in commands.items():
        gpu={'train':8,'export':4,'score':1,'report':0}[mode];gres=f'#SBATCH --gres=gpu:{gpu}\n' if gpu else ''
        text=f'''#!/bin/bash
#SBATCH --job-name=SP_B1_4096x8_{mode}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={32 if mode=='train' else 16 if mode=='export' else 8}
#SBATCH --mem={240 if mode=='train' else 128 if mode=='export' else 48}G
{gres}#SBATCH --partition=3090,4090,a6000
#SBATCH --time={72 if mode=='train' else 18 if mode=='export' else 12 if mode=='score' else 2}:00:00
#SBATCH --no-requeue
#SBATCH --output={DOC}/LOGS/{mode}-%j.out
#SBATCH --error={DOC}/LOGS/{mode}-%j.err
'''+common+check+f'exec {command}\n'
        (RUN/f'{mode}.sbatch').write_text(text)
    reg=(ROOT/'docs/superpoint_token_reconstruction_20261121/register_tensorboard.py').read_text();reg=reg.replace("RUN=ROOT/'experiments/superpoint_token_reconstruction_20261121_v1'",f"RUN=Path({str(RUN)!r})");(DOC/'register_tensorboard.py').write_text(reg)
    for f in [*source.rglob('*.py'),*stage.glob('*.py')]:ast.parse(f.read_text())
    for f in [*RUN.glob('*.sbatch'),RUN/'train.sh']:subprocess.run(['bash','-n',str(f)],check=True)
    files=sorted([*source.rglob('*.py'),*code.rglob('*.py'),*stage.glob('*.py'),*RUN.glob('*.sbatch'),RUN/'train.sh',arm/'configuration.json',RUN/pin.name,comparison/'CONFIGURATION.json'])
    (RUN/'SOURCE_SHA256SUMS').write_text(''.join(digest(f)+'  '+str(f.relative_to(RUN))+'\n' for f in files));subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=RUN,stdout=subprocess.DEVNULL,check=True)
    identity=dict(status='PREPARED_NOT_SUBMITTED',run=str(RUN),tokens=4096,children=8,gaussians=32768,epochs=4,updates=4172,global_batch=8,seed=42,trained_decoder_loaded=False,safe_native_head_from_step1=True,shared_b1_baseline_not_modified=True,source_sha256=digest(RUN/'SOURCE_SHA256SUMS'),isolated_dependency_changes=edits,all_new_checkpoints_and_images_under_mawb=True,gpu_smoke='PENDING',tensorboard_alias=cfg['tensorboard_alias'],tensorboard_logdir=str(arm/'tensorboard'),resources='8GPU smoke+train,4GPU export,1GPU score,CPU report; partitions3090,4090,a6000')
    write(RUN/'PREPARED.json',identity);write(DOC/'MANIFEST.json',identity);print(json.dumps(identity,indent=2))

if __name__=='__main__':main()
