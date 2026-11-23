"""Seal independent B3 surface-ownership full4 experiment; submit separately."""
from pathlib import Path
import ast,hashlib,json,shutil,subprocess
from sprecon.prepare_siu3r import adapt_export

ROOT=Path(__file__).resolve().parents[1]
PY='/space/mawb/anaconda3/envs/tokengs/bin/python'


def trainer(text):
    text=text.replace("cfg['arm']=='B2'","cfg['arm'] in ('B2','B3')")
    text=text.replace('    for update_index in range(limit):','    surface_observed=torch.zeros(2,device=device)\n    for update_index in range(limit):')
    old="        allocation=model.core.reconstruction.sp_initializer.last"
    text=text.replace(old,"""        surface=model.core.reconstruction.sp_centers.last
        surface_observed+=torch.stack(((surface['component_count']>1).sum(),surface['component_count'].numel()*torch.ones((),device=device)))
        metrics.update(surface_components_mean=float(surface['component_count'].float().mean()),surface_multicomponent_fraction=float((surface['component_count']>1).float().mean()),surface_singleton_child_fraction=float((surface['count']==1).float().mean()),surface_cross_component_weight=float(surface['weights'].masked_fill(surface['allowed'],0).sum()),surface_child_extent_mean=float(surface['centers'].std(-2).norm(dim=-1).mean()),surface_residual_limit_ratio=float((surface['residual'].abs()/surface['limit'][...,None].clamp_min(1e-12)).mean()))
"""+old)
    text=text.replace("            writer.add_scalar('lr/native',weights['lr'],step+1)","            for k in metrics:\n                if k.startswith(('surface_','support_')):writer.add_scalar('structure/'+k,metrics[k],step+1)\n            writer.add_scalar('lr/native',weights['lr'],step+1)")
    text=text.replace("        if not a.smoke and (step+1)%1043==0:","        if not a.smoke and ((step+1)==100 or (step+1)%250==0 or (step+1)%1043==0):")
    text=text.replace("            adam.consolidate_state_dict(to=0)","            rng_by_rank=[None]*world\n            dist.all_gather_object(rng_by_rank,dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state()))\n            adam.consolidate_state_dict(to=0)")
    text=text.replace("progress=dict(epoch=(step+1)//1043,update_in_epoch=0,full_updates=step+1),meta=meta)","progress=dict(epoch=(step+1)//1043,update_in_epoch=(step+1)%1043,full_updates=step+1),meta=meta,rng_by_rank=rng_by_rank)")
    text=text.replace('    log.close()',"    dist.all_reduce(surface_observed)\n    if a.smoke:assert surface_observed[0]>0,'No multi-component tokens in actual smoke inputs; refuse formal B3'\n    if rank==0:write(out/'SURFACE_OBSERVATIONS.json',dict(multicomponent_tokens=int(surface_observed[0]),observed_tokens=int(surface_observed[1]),fraction=float(surface_observed[0]/surface_observed[1])))\n    log.close()")
    ast.parse(text);return text


def main():
    parent=ROOT/'experiments/superpoint_token_reconstruction_20261121_v1'
    run=ROOT/'experiments/superpoint_surface_components_20261122_v1'
    doc=ROOT/'docs/superpoint_surface_components_20261122'
    assert not run.exists(),'Never overwrite an attempt'
    run.mkdir();doc.mkdir(exist_ok=True);(doc/'LOGS').mkdir(exist_ok=True)
    source=run/'source';shutil.copytree(ROOT/'sprecon',source/'sprecon',ignore=shutil.ignore_patterns('__pycache__'))
    (source/'sprecon/train.py').write_text(trainer((parent/'source/sprecon/train.py').read_text()))
    (run/'model_code').symlink_to(parent/'model_code',target_is_directory=True)
    (run/'tensorboard_comparison').symlink_to(parent/'tensorboard_comparison',target_is_directory=True)
    arm=run/'B3';arm.mkdir()
    artifacts=Path('/space/blocks/mawb_superpoint_surface_components_20261122_v1')
    assert not artifacts.exists(),'Never overwrite artifacts'
    (artifacts/'B3/train').mkdir(parents=True);(artifacts/'B3/siu3r').mkdir()
    (arm/'train').symlink_to(artifacts/'B3/train',target_is_directory=True)
    (arm/'siu3r').symlink_to(artifacts/'B3/siu3r',target_is_directory=True)
    for folder in ('smoke','tensorboard','smoke_tensorboard','LOGS'):(arm/folder).mkdir()
    cfg=json.loads((parent/'B2/configuration.json').read_text())
    cfg.update(artifact_root=str(artifacts),arm='B3',run_root=str(arm),training_root=str(arm/'train'),evaluation_checkpoint=str(arm/'train/checkpoint_final_live.pt'),report_directory=str(doc),
        new_method='surface_component_child_ownership',checkpoint_policy='rolling model+optimizer+per-rank RNG at100/every250/epochs, keep recovery checkpoint',
        model_changes=['B2 SP construction/allocation/init and learned parameter shapes retained','input-only adaptive distance connected components of same K16 supports','exact64 child allocation, sqrt(count) largest remainder; no component deletion','hard child/component attention masks, deterministic cyclic support seed prior','component-wise confidence/extent residual, gap-limited Euclidean residual','safe native scale/rotation activation excludes discarded expm1 graph'],
        experimental_changes=['B3 surface decomposition + explicit Child ownership only; no structure classifier or new loss'],
        position_activation='same-component barycenter + component/gap-bounded tanh residual; count<3/degenerate controlled 2radius tanh fallback',
        geometry_initialization='identical B2 SP initialization and local supportK16',
        surface_components=dict(support_k=16,jump_ratio=2.5,max_components=16,child_budget=64,seed_distance_logit_strength=2.,cross_component_residual_gap_fraction=.2),
        parent_B2_config=str(parent/'B2/configuration.json'),source_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    cfg['method_package_sha256']=hashlib.sha256(''.join(str(f.relative_to(source))+hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(source.rglob('*.py'))).encode()).hexdigest()
    (arm/'configuration.json').write_text(json.dumps(cfg,indent=2)+'\n')
    stage=run/'siu3r_protocol';stage.mkdir()
    export_text=adapt_export((parent/'model_code/scripts/export_qp_anchor_instok_adapt.py').read_text())
    line="            pred=model.generate_unposed(batch['images_input'],batch['intrinsics_all'][:,:2]);render=model.render_generated_gt(pred,batch)"
    assert export_text.count(line)==1
    export_text=export_text.replace(line,"            pred=model.generate_unposed(batch['images_input'],batch['intrinsics_all'][:,:2])\n            if i<4:\n                torch.save({k:v.detach().cpu() for k,v in model.core.reconstruction.sp_centers.last.items()},root/f'SURFACE_FINAL_{i:04d}.pt')\n            render=model.render_generated_gt(pred,batch)")
    (stage/'export_original.py').write_text(export_text)
    siu=(ROOT/'sprecon/siu3r_protocol.py').read_text().replace("choices=['B1','B2']","choices=['B1','B2','B3']")
    (stage/'siu3r_protocol.py').write_text(siu)
    shutil.copy2(ROOT/'sprecon/surface_report.py',stage/'surface_report.py')
    common=(parent/'pipeline.sh').read_text().split("trap 'rc=$?;",1)[0]
    common=common.replace(f'export PYTHONPATH={parent}/source:/space/mawb/.tb_deps',f'export PYTHONPATH={source}:{parent}/source:/space/mawb/.tb_deps').replace(f'cd {parent}/source',f'cd {source}')
    verify=f'cd {run}\nsha256sum --check SOURCE_SHA256SUMS\n'
    body=common+verify+f'''trap 'rc=$?; {PY} -m sprecon.failure {arm} "$rc"' ERR
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {arm} --smoke
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {arm}
'''
    (run/'train.sh').write_text(body)
    commands=dict(train=f"{PY} {parent}/model_code/scripts/scannet_data_snapshot.py --manifest {cfg['dataset_snapshot_manifest']} --sha256 {cfg['dataset_snapshot_sha256']} --splits train val -- bash {run}/train.sh")
    for mode in ('export','score'):
        command=f'{PY} {stage}/siu3r_protocol.py --run {run} --stage {mode} --arm B3 --source {stage}'
        if mode=='export':command=f"{PY} {parent}/model_code/scripts/scannet_data_snapshot.py --manifest {cfg['dataset_snapshot_manifest']} --sha256 {cfg['dataset_snapshot_sha256']} --splits val -- {command}"
        commands[mode]=command
    commands['report']=f'{PY} {stage}/surface_report.py --run {run}'
    for mode,command in commands.items():
        gpu={'train':8,'export':4,'score':1,'report':0}[mode]
        resources=f'#SBATCH --gres=gpu:{gpu}\n' if gpu else ''
        script=f'''#!/bin/bash
#SBATCH --job-name=SP_B3_{mode}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={32 if mode=='train' else 16 if mode=='export' else 8}
#SBATCH --mem={240 if mode=='train' else 128 if mode=='export' else 48}G
{resources}#SBATCH --partition=3090,4090,a6000
#SBATCH --time={36 if mode=='train' else 12 if mode!='report' else 2}:00:00
#SBATCH --no-requeue
#SBATCH --output={doc}/LOGS/{mode}-%j.out
#SBATCH --error={doc}/LOGS/{mode}-%j.err
'''+common+verify+f'exec {command}\n'
        (run/f'{mode}.sbatch').write_text(script)
    for f in [*source.rglob('*.py'),*stage.glob('*.py')]:ast.parse(f.read_text())
    for f in [*run.glob('*.sbatch'),run/'train.sh']:subprocess.run(['bash','-n',str(f)],check=True)
    files=sorted([*source.rglob('*.py'),*stage.glob('*.py'),*run.glob('*.sbatch'),run/'train.sh',arm/'configuration.json'])
    (run/'SOURCE_SHA256SUMS').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(run))+'\n' for f in files))
    subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=run,stdout=subprocess.DEVNULL,check=True)
    metadata=dict(status='PREPARED_NOT_SUBMITTED',run=str(run),arm=str(arm),report=str(doc),source_sha256=hashlib.sha256((run/'SOURCE_SHA256SUMS').read_bytes()).hexdigest(),formal_updates=4172,epochs=4,shared_B2_parameters_identical_initialization=True,trained_B0_decoder_loaded=False,baseline_evaluation='reuse historical B0 SIU3R; no rerun',gpu_validation='PENDING smoke gate',parent_B1_B2_unchanged=True)
    (doc/'MANIFEST.json').write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(metadata,indent=2))

if __name__=='__main__':main()
