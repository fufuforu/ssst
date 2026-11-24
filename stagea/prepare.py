"""Prepare fixed-65536-GS runs without modifying any existing experiment."""
from pathlib import Path
import ast,hashlib,json,shutil,subprocess
from sprecon.budget_variant import repair_exporter_import_order
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/stage_a_20261123_v1'
BASE=ROOT/'experiments/superpoint_b1_4096x8_20261123_v1'
REF=ROOT/'experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2'
PY='/space/mawb/anaconda3/envs/tokengs/bin/python'
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def prepare():
    assert not RUN.exists(),'Never overwrite a run'
    RUN.mkdir();(RUN/'reports').mkdir();(RUN/'local').mkdir()
    configs={}
    for label,t,k in [('A1',2048,32),('A2',4096,16)]:
        run=RUN/label;doc=run/'reports';doc.mkdir(parents=True);(doc/'LOGS').mkdir()
        for folder in ['source','model_code','siu3r_protocol']:
            shutil.copytree(BASE/folder,run/folder,ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(ROOT/'stagea',run/'source/stagea',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(BASE/'SAM_CACHE_SHA256.json',run/'SAM_CACHE_SHA256.json')
        arm=run/'B1';arm.mkdir()
        for f in ['train','smoke','tensorboard','smoke_tensorboard','pilot/smoke','pilot/smoke_tensorboard']:(arm/f).mkdir(parents=True)
        cfg=read(BASE/'B1/configuration.json')
        for key in ['replay_source','replay_first_updates','parent_method_package_sha256','numeric_fix_git_commit']:cfg.pop(key,None)
        cfg.update(recipe=f'STAGE_A_{label}_fresh4',experiment_id=label,architecture=f'STAGE_A_B1_{t}X{k}',run_root=str(arm),training_root=str(arm/'train'),evaluation_checkpoint=str(arm/'train/checkpoint_final_live.pt'),code_snapshot=str(run/'model_code'),report_directory=str(doc),artifact_root=str(run),token_count=t,children_per_token=k,num_gaussians=65536,seed=42,
            tensorboard_alias=f'StageA_{label}_{t}x{k}',new_method='B1_superpoint_initialization_fixed65536',sam_cache_manifest=str(run/'SAM_CACHE_SHA256.json'),
            required_budget_native_options=dict(num_gs_tokens=t,num_gaussians_per_token=k),
            geometry_initialization=f'B1 capped sqrt-count Superpoint allocation + within-SP FPS, exact {t} anchors; sixth-neighbor radius',
            model_changes=[f'{t} tokens, {k} children; same2048 feature dim and SH1 free offsets','native heads constructed fresh at actual K','semantic regrouping uses actual K and first K frozen ZERO child embeddings'],
            experimental_changes=['fixed65536GS token/child allocation; head parameter count and attention cost change'],
            comparison_caveat='Same B1 geometry/supervision/4172 updates; parameter/RNG/head shapes and anchor radii change with budget. No trained decoder transfer. Single seed42.',
            reference_report=str(ROOT/'docs/superpoint_token_reconstruction_20261121'),reference_B1_run=str(REF),stage_a_root=str(RUN),stage_a_label=label,
            source_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
        cfg['options']=dict(cfg['options'],num_gs_tokens=t,num_gaussians_per_token=k)
        cfg['dependencies']='five-offset smoke -> fresh32 sequential pilot -> pilot audit -> fresh4172 -> export1860 -> SIU3R -> paired room report'
        cfg['model_key']='qp_anchor1_unposed_gt_scale_ablation'
        for key in ['total_task_parameters','native_parameters','reconstruction_parameters','understanding_parameters']:cfg.pop(key,None)
        source=run/'source';trainer=source/'sprecon/train.py';text=trainer.read_text()
        text=text.replace("p.add_argument('--smoke',action='store_true');a=p.parse_args()", "p.add_argument('--smoke',action='store_true');p.add_argument('--pilot',action='store_true');a=p.parse_args()")
        needle="    rank,local,world=(int(os.environ[n])"
        replacement="    if a.pilot:\n        a.smoke=True;cfg=dict(cfg,run_root=str(run/'pilot'),smoke_offsets=list(range(32)))\n        run=run/'pilot';out=run/'smoke'\n    rank,local,world=(int(os.environ[n])"
        assert needle in text;text=text.replace(needle,replacement)
        # The formal process independently reconstructs seed42; never continues pilot weights.
        trainer.write_text(text);ast.parse(text)
        # Export paired token/geometry state for 16 windows / 8 physical rooms selected before results.
        windows=read(Path(cfg['cohort']))['records'];by_room={}
        for i,w in enumerate(windows):by_room.setdefault(w['scene'].split('_')[0],[]).append(i)
        eligible=[r for r in sorted(by_room) if len(by_room[r])>=2]
        # Deterministic spread through sorted rooms, independent of errors/outcomes.
        selected=[eligible[i*(len(eligible)-1)//7] for i in range(8)]
        ids=[i for r in selected for i in by_room[r][:2]];write(RUN/'local/windows.json',dict(selection='eight evenly spaced eligible physical rooms; first two windows each; outcome independent',rooms=selected,indices=ids,records=[windows[i] for i in ids],adaptation_views='Context2 only',heldout_views='Novel4; never adaptation'))
        exp=run/'siu3r_protocol/export_original.py';text=repair_exporter_import_order(exp.read_text());needle="            render=model.render_generated_gt(pred,batch)"
        capture=f"""            if i in {ids!r}:
                state=model.core.reconstruction.anchor_seed
                diag=root/'stage_a_states';diag.mkdir(exist_ok=True)
                torch.save(dict(index=i,name=name,gaussians=pred['gaussians'].detach().cpu(),anchor_seed={{k:v.detach().cpu() for k,v in state.items() if torch.is_tensor(v)}},plan={{k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in state['plan'].items()}}),diag/f'{{i:04d}}.pt')
            render=model.render_generated_gt(pred,batch)"""
        assert needle in text;text=text.replace(needle,capture);exp.write_text(text);ast.parse(text)
        cfg['method_package_sha256']=hashlib.sha256(''.join(str(p.relative_to(source))+sha(p) for p in sorted(source.rglob('*.py'))).encode()).hexdigest()
        write(arm/'configuration.json',cfg);configs[label]=cfg
        (run/'tensorboard_comparison').mkdir();write(run/'tensorboard_comparison/CONFIGURATION.json',dict(paths={'B1':str(arm/'tensorboard')},aliases={cfg['tensorboard_alias']:str(arm/'tensorboard')},epoch4_step=4172))
        common=(BASE/'train.sh').read_text().split('cd '+str(BASE)+'\n')[0].replace(str(BASE),str(run))
        common+=f'cd {run}\nsha256sum --check SOURCE_SHA256SUMS\n'
        snapshot=f"{PY} {run}/model_code/scripts/scannet_data_snapshot.py --manifest {cfg['dataset_snapshot_manifest']} --sha256 {cfg['dataset_snapshot_sha256']}"
        worker=f'{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {arm}'
        pipeline=common+f"trap 'rc=$?; {PY} -m sprecon.failure {arm} \"$rc\"' ERR\n"+worker+' --smoke\n'+worker+' --pilot\n'+f'{PY} -m stagea.pilot_gate --arm {arm}\n'+worker+'\n'
        (run/'train.sh').write_text(pipeline)
        cmds={'train':snapshot+f' --splits train val -- bash {run}/train.sh','export':snapshot+f' --splits val -- {PY} {run}/siu3r_protocol/siu3r_protocol.py --run {run} --stage export --arm B1 --source {run}/siu3r_protocol','score':f'{PY} {run}/siu3r_protocol/siu3r_protocol.py --run {run} --stage score --arm B1 --source {run}/siu3r_protocol','report':f'{PY} -m stagea.report --run {run}'}
        for mode,cmd in cmds.items():
            gpu={'train':8,'export':4,'score':1,'report':0}[mode]
            script=f'''#!/bin/bash
#SBATCH --job-name=StageA_{label}_{mode}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={32 if mode=='train' else 16 if mode=='export' else 8}
#SBATCH --mem={240 if mode=='train' else 128 if mode=='export' else 48}G
#SBATCH --partition=3090,4090,a6000
#SBATCH --time={72 if mode=='train' else 18 if mode=='export' else 12 if mode=='score' else 2}:00:00
#SBATCH --no-requeue
#SBATCH --output={doc}/LOGS/{mode}-%j.out
#SBATCH --error={doc}/LOGS/{mode}-%j.err
'''
            if gpu:script+=f'#SBATCH --gres=gpu:{gpu}\n'
            (run/f'{mode}.sbatch').write_text(script+common+f'exec {cmd}\n')
        for p in [*source.rglob('*.py'),*run.joinpath('siu3r_protocol').glob('*.py')]:ast.parse(p.read_text())
        for p in [run/'train.sh',*run.glob('*.sbatch')]:subprocess.run(['bash','-n',str(p)],check=True)
        files=sorted([*source.rglob('*.py'),*run.joinpath('model_code').rglob('*.py'),*run.joinpath('siu3r_protocol').glob('*.py'),*run.glob('*.sbatch'),run/'train.sh',arm/'configuration.json',run/'SAM_CACHE_SHA256.json',run/'tensorboard_comparison/CONFIGURATION.json'])
        (run/'SOURCE_SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(run))+'\n' for p in files))
        write(run/'PREPARED.json',dict(status='PREPARED_NOT_SUBMITTED',tokens=t,children=k,gaussians=65536,seed=42,epochs=4,updates=4172,source_manifest_sha256=sha(run/'SOURCE_SHA256SUMS'),gpu_checks='PENDING',B1_checkpoint_loaded=False))
    print(RUN)
if __name__=='__main__':prepare()
