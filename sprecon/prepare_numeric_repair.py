"""Prepare an isolated B1 replay/repair + full4 run; never touch the live B2."""
from pathlib import Path
import argparse,ast,hashlib,json,os,re,shutil,subprocess

ROOT=Path(__file__).resolve().parents[1]
PY='/space/mawb/anaconda3/envs/tokengs/bin/python'


def adapt_trainer(text,old_identity):
 old_identity=Path(old_identity).resolve()
 text=text.replace('from sprecon.model import install','from sprecon.model import install\nfrom sprecon.numeric_guard import NumericHeadGuard')
 original='    model._anchor_diagnostic_config=cfg;model._anchor_smoke=a.smoke'
 assert text.count(original)==1
 text=text.replace(original,original+"\n    numeric_guard=NumericHeadGuard(model.core.reconstruction,out,rank,require_reproduction=not a.smoke,replay_root=cfg['replay_source'])")
 original="        write(out/'INITIALIZATION_IDENTITY.json',dict(seed=42"
 assert text.count(original)==1
 text=text.replace(original,f"        assert common.hexdigest()==json.loads(Path({str(old_identity)!r}).read_text())['common_trainable_parameter_sha256'],'Replay initialization differs from failed run'\n"+original)
 original="writer=SummaryWriter(str(run/('smoke_tensorboard' if a.smoke else 'tensorboard'))) if rank==0 else None"
 assert text.count(original)==1
 text=text.replace(original,"writer=SummaryWriter(str(run/('smoke_tensorboard' if a.smoke else 'tensorboard')),purge_step=0) if rank==0 else None")
 original='        loss,metrics,lr,lu=ddp(batch,step)'
 assert text.count(original)==1
 text=text.replace(original,'        numeric_guard.begin(step,index)\n'+original)
 original="            raise\n        norm=math.sqrt(sum(v*v for v in branch_norms.values()))"
 assert text.count(original)==1
 text=text.replace(original,"            loss,metrics,lr,lu,branch_norms=numeric_guard.repair_and_retry(ddp,batch,step,metrics,adam,clip_independent_branches)\n        norm=math.sqrt(sum(v*v for v in branch_norms.values()))")
 original="        if not a.smoke and (step+1)%1043==0:"
 assert text.count(original)==1
 text=text.replace(original,"        if not a.smoke and ((step+1)==100 or (step+1)==119 or (step+1)%250==0 or (step+1)%1043==0):")
 original='            adam.consolidate_state_dict(to=0)'
 assert text.count(original)==1
 text=text.replace(original,"            rng_by_rank=[None]*world\n            dist.all_gather_object(rng_by_rank,dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state()))\n"+original)
 text=text.replace("progress=dict(epoch=(step+1)//1043,update_in_epoch=0,full_updates=step+1),meta=meta)","progress=dict(epoch=(step+1)//1043,update_in_epoch=(step+1)%1043,full_updates=step+1),meta=meta,rng_by_rank=rng_by_rank,numeric_guard_fixed=numeric_guard.fixed)")
 original='    log.close()'
 assert text.count(original)==1
 text=text.replace(original,"    if not a.smoke:assert numeric_guard.fixed and (out/'NUMERIC_REPAIR_CONFIRMED.json').exists(),'Actual overflow mechanism not confirmed'\n"+original)
 ast.parse(text);return text


def main():
 p=argparse.ArgumentParser();p.add_argument('--suffix',default='v1');a=p.parse_args();assert re.fullmatch(r'v[0-9]+',a.suffix)
 run=(ROOT/'experiments/superpoint_token_reconstruction_20261121_v1').resolve();repair=run/('B1_numericfix_'+a.suffix);view=run/('numericfix_comparison_'+a.suffix);doc=ROOT/'docs/superpoint_token_reconstruction_20261121'
 assert not repair.exists() and not view.exists(),'Do not overwrite a repair attempt'
 assert (run/'B1/train/INITIALIZATION_IDENTITY.json').is_file()
 repair.mkdir();view.mkdir()
 shutil.copy2(ROOT/'sprecon/replay_preflight.py',repair/'preflight.py')
 source=repair/'source';shutil.copytree(run/'source/sprecon',source/'sprecon',ignore=shutil.ignore_patterns('__pycache__'))
 for name in ('numeric_head.py','numeric_guard.py'):shutil.copy2(ROOT/'sprecon'/name,source/'sprecon'/name)
 trainer=adapt_trainer((run/'source/sprecon/train.py').read_text(),run/'B1/train/INITIALIZATION_IDENTITY.json');(source/'sprecon/train.py').write_text(trainer)
 cfg=json.loads((run/'B1/configuration.json').read_text());cfg.update(run_root=str(repair),training_root=str(repair/'train'),evaluation_checkpoint=str(repair/'train/checkpoint_final_live.pt'),
   numeric_repair='remove discarded absolute-position expm1 graph after actual overflow reproduction; preserve active anchored center/shape/rotation functions',
   replay_source=str(run/'B1/train'),replay_first_updates=118,checkpoint_policy='rolling optimizer+per-rank RNG at100/119/250 and epochs',smoke_offsets=[0,1,2,1391,4171])
 cfg.update(parent_method_package_sha256=cfg['method_package_sha256'],method_package_sha256=hashlib.sha256(''.join(str(f.relative_to(source))+hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(source.rglob('*.py'))).encode()).hexdigest(),numeric_fix_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
 (repair/'configuration.json').write_text(json.dumps(cfg,indent=2)+'\n')
 for name in ('smoke','train','smoke_tensorboard','LOGS'):(repair/name).mkdir()
 backup=repair/'failed_86816_tensorboard';backup.mkdir()
 for file in (run/'B1/tensorboard').glob('events.out.tfevents.*'):shutil.copy2(file,backup/file.name)
 (repair/'tensorboard').symlink_to(run/'B1/tensorboard',target_is_directory=True)
 for name,target in dict(B0=run/'B0',B1=repair,B2=run/'B2',source=run/'source',model_code=run/'model_code',tensorboard_comparison=run/'tensorboard_comparison').items():
  (view/name).symlink_to(target,target_is_directory=True)
 common=(run/'pipeline.sh').read_text().split("trap 'rc=$?;",1)[0]
 common=common.replace(f'export PYTHONPATH={run}/source:/space/mawb/.tb_deps',f'export PYTHONPATH={source}:{run}/source:/space/mawb/.tb_deps').replace(f'cd {run}/source',f'cd {source}')
 body=common+f'''cd {repair}
sha256sum --check SOURCE_SHA256SUMS
trap 'rc=$?; {PY} -m sprecon.failure {repair} "$rc"' ERR
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {repair} --smoke
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.train --run-root {repair}
{PY} -m torch.distributed.run --standalone --nproc_per_node=8 -m -- sprecon.evaluate --run {view} --arm B1
'''
 (repair/'run.sh').write_text(body)
 batch=f'''#!/bin/bash
#SBATCH --job-name=SPToken_B1_numericfix_full4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --gres=gpu:8
#SBATCH --partition=3090,4090,a6000
#SBATCH --time=36:00:00
#SBATCH --no-requeue
#SBATCH --output={doc}/LOGS/B1-numericfix-%j.out
#SBATCH --error={doc}/LOGS/B1-numericfix-%j.err
set -euo pipefail
export PYTHONPATH={source}:{run}/source:{run}/model_code
/usr/bin/python3 {repair}/preflight.py --trainer {source}/sprecon/train.py --config {repair}/configuration.json --output {repair}/REPLAY_PREFLIGHT.json
exec {PY} {run}/model_code/scripts/scannet_data_snapshot.py --manifest {cfg['dataset_snapshot_manifest']} --sha256 {cfg['dataset_snapshot_sha256']} --splits train val -- bash {repair}/run.sh
'''
 (repair/'run.sbatch').write_text(batch)
 subprocess.run(['/usr/bin/python3',str(repair/'preflight.py'),'--trainer',str(source/'sprecon/train.py'),'--config',str(repair/'configuration.json'),'--output',str(repair/'REPLAY_PREFLIGHT.json')],cwd='/tmp',check=True)
 for file in source.rglob('*.py'):ast.parse(file.read_text())
 for file in ('run.sh','run.sbatch'):subprocess.run(['bash','-n',str(repair/file)],check=True)
 files=[*sorted(source.rglob('*.py')),repair/'configuration.json',repair/'run.sh',repair/'run.sbatch',repair/'preflight.py']
 (repair/'SOURCE_SHA256SUMS').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(repair))+'\n' for f in files))
 subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=repair,check=True)
 metadata=dict(repair=str(repair),comparison_view=str(view),original_failed_run=str(run/'B1'),B2_unchanged=True,
  source_sha256=hashlib.sha256((repair/'SOURCE_SHA256SUMS').read_bytes()).hexdigest(),validation='CPU tests; real step119 root-cause proof/forward equivalence/finite GPU backward still pending',
  formal_protocol='same seed42/common initialization hash and data order; replay until actual unused-position overflow, repair same unstepped batch, continue exactly4172 valid updates',
  no_B0_decoder_loaded=True,optimizer_consumes_nonfinite_gradients=False)
 (repair/'PREPARED.json').write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(metadata,indent=2))

if __name__=='__main__':main()
