"""Freeze SIU3R post-training jobs without altering either running training process."""
from pathlib import Path
import ast,hashlib,json,shutil,subprocess


def adapt_export(source):
 old="ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))"
 assert source.count(old)==1
 source=source.replace(old,"ROOT=Path(os.environ['SP_BASE_CODE']);sys.path.insert(0,str(ROOT))")
 old="model=AnchorQPUnposedGT(opt,config=UnifiedQueryConfig(**saved['meta']['config']),scene_scale_head=False,adaptation_config=cfg).to(device);target=task_state(model);assert set(target)==set(saved['model'])"
 assert source.count(old)==1
 source=source.replace(old,"model=AnchorQPUnposedGT(opt,config=UnifiedQueryConfig(**saved['meta']['config']),scene_scale_head=False,adaptation_config=cfg).to(device)\n    from sprecon.model import install as install_sp\n    install_sp(model,os.environ['SP_ARM'])\n    target=task_state(model);assert set(target)==set(saved['model'])")
 old="    localbase=Path(os.environ['SSST_RUNTIME_CONFIG']).parent.parent\n    windows=json.loads((localbase/'cohort.json').read_text())['records'];refs={r['name']:r for r in json.loads((localbase/'reference_manifest.json').read_text())['records']};assert len(windows)==1860"
 assert source.count(old)==1
 source=source.replace(old,"    windows=json.loads(Path(cfg['cohort']).read_text())['records'];refs={r['name']:r for r in json.loads(Path(os.environ['SP_REFERENCE_MANIFEST']).read_text())['records']};assert len(windows)==1860")
 ast.parse(source);return source


def main():
 root=Path(__file__).resolve().parents[1];run=root/'experiments/superpoint_token_reconstruction_20261121_v1';doc=root/'docs/superpoint_token_reconstruction_20261121';stage=run/'siu3r_protocol'
 stage.mkdir(exist_ok=False)
 source=root/'experiments/qpanchor1_instok_numericfix_20261102_v4/code/scripts/export_qp_anchor_instok_adapt.py'
 (stage/'export_original.py').write_text(adapt_export(source.read_text()));shutil.copy2(root/'sprecon/siu3r_protocol.py',stage/'siu3r_protocol.py')
 common=(run/'pipeline.sh').read_text().split("trap 'rc=$?;",1)[0]
 py='/space/mawb/anaconda3/envs/tokengs/bin/python'
 cfg=json.loads((run/'B1/configuration.json').read_text())
 for arm in ('B1','B2'):
  for mode in ('export','score'):
   command=f'{py} {stage}/siu3r_protocol.py --run {run} --stage {mode} --arm {arm} --source {stage}'
   if mode=='export':command=f"{py} {run}/model_code/scripts/scannet_data_snapshot.py --manifest {cfg['dataset_snapshot_manifest']} --sha256 {cfg['dataset_snapshot_sha256']} --splits val -- {command}"
   body=common+f'cd {stage}\nsha256sum --check SHA256SUMS\nexec {command}\n'
   resources=dict(gpus=4 if mode=='export' else 1,cpus=16 if mode=='export' else 8,mem='128G' if mode=='export' else '48G')
   script=f'''#!/bin/bash
#SBATCH --job-name=SP_SIU_{arm}_{mode}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={resources['cpus']}
#SBATCH --mem={resources['mem']}
#SBATCH --gres=gpu:{resources['gpus']}
#SBATCH --partition=3090,4090,a6000
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output={doc}/LOGS/SIU-{arm}-{mode}-%j.out
#SBATCH --error={doc}/LOGS/SIU-{arm}-{mode}-%j.err
'''+body
   (stage/f'{arm}_{mode}.sbatch').write_text(script)
 summary=f'''#!/bin/bash
#SBATCH --job-name=SP_SIU_summary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=3090,4090,a6000
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output={doc}/LOGS/SIU-summary-%j.out
#SBATCH --error={doc}/LOGS/SIU-summary-%j.err
'''+common+f'cd {stage}\nsha256sum --check SHA256SUMS\nexec {py} {stage}/siu3r_protocol.py --run {run} --stage summary\n'
 (stage/'summary.sbatch').write_text(summary)
 for file in [*stage.glob('*.py')]:ast.parse(file.read_text())
 for file in stage.glob('*.sbatch'):subprocess.run(['bash','-n',str(file)],check=True)
 files=sorted([*stage.glob('*.py'),*stage.glob('*.sbatch')]);(stage/'SHA256SUMS').write_text(''.join(hashlib.sha256(file.read_bytes()).hexdigest()+'  '+file.name+'\n' for file in files))
 subprocess.run(['sha256sum','--check','SHA256SUMS'],cwd=stage,check=True)
 print(stage)

if __name__=='__main__':main()
