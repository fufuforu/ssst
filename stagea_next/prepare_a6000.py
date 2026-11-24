"""Recover the failed fresh1024 arm on node15 using four A6000s and accumulation2."""
from pathlib import Path
import ast,datetime,hashlib,json,shutil,subprocess
from stagea_next.four_gpu import trainer,pilot_gate
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'experiments/stage_a2_next_20261124_v1/anchor1024_fresh4'
RUN=ROOT/'experiments/stage_a2_anchor1024_a6000_node15_20261124_v2'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 RUN.mkdir(exist_ok=True);assert not (RUN/'PREPARED.json').exists() and not (RUN/'SUBMITTED.json').exists()
 assert 'Ran 3 tests' in (RUN/'CPU_EQUIVALENCE.log').read_text() and 'OK' in (RUN/'CPU_EQUIVALENCE.log').read_text()
 # The failed attempt is kept intact and has never reached one optimizer step.
 assert not (OLD/'B1/smoke/SMOKE_PASSED.json').exists()
 assert all(p.stat().st_size==0 for p in (OLD/'B1/smoke').glob('updates_rank*.jsonl'))
 subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=OLD,stdout=subprocess.DEVNULL,check=True)
 (RUN/'reports/LOGS').mkdir(parents=True)
 shutil.copytree(OLD/'source',RUN/'source',ignore=shutil.ignore_patterns('__pycache__'))
 for p in (ROOT/'stagea_next').glob('*.py'):shutil.copy2(p,RUN/'source/stagea_next'/p.name)
 # The model and initialization factories themselves are identical to the prior scientific setup.
 assert digest(OLD/'source/stagea_next/wide.py')==digest(ROOT/'stagea_next/wide.py')
 oldtree=ast.parse((OLD/'source/stagea_next/runtime.py').read_text());newtree=ast.parse((ROOT/'stagea_next/runtime.py').read_text())
 for name in ['build','initialize_training','make_eval_model','audit_understanding']:
  fn=lambda tree:ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name))
  assert fn(oldtree)==fn(newtree),name
 (RUN/'model_code').symlink_to((OLD/'model_code').resolve(),target_is_directory=True)
 (RUN/'source/sprecon/train.py').write_text(trainer((OLD/'source/sprecon/train.py').read_text()))
 (RUN/'source/stagea/pilot_gate.py').write_text(pilot_gate((OLD/'source/stagea/pilot_gate.py').read_text()))
 shutil.copytree(OLD/'siu3r_protocol',RUN/'siu3r_protocol',ignore=shutil.ignore_patterns('__pycache__'))
 arm=RUN/'B1';arm.mkdir()
 for f in ['smoke','train','pilot/smoke']:(arm/f).mkdir(parents=True)
 cfg=read(OLD/'B1/configuration.json');oldcfg=dict(cfg)
 for k in ['run_root','training_root','evaluation_checkpoint','report_directory','artifact_root']:
  cfg[k]=cfg[k].replace(str(OLD),str(RUN))
 cfg.update(world_size=4,gradient_accumulation_steps=2,global_batch=8,experiment_id='anchor1024_fresh4_a6000_node15_v2',tensorboard_alias='StageA2_anchor1024_fresh4_A6000_node15_v2',hardware_recovery_origin=str(OLD),hardware_recovery_policy='4GPU A6000 node15; accumulation2; no model/loss/budget changes; new source init, no failed-attempt weights')
 cfg['training_recipe']=dict(cfg['training_recipe'],world_size=4,gradient_accumulation_steps=2)
 write(arm/'configuration.json',cfg)
 # Exactly enumerate configuration differences; architecture/signal/budget unchanged.
 write(RUN/'CONFIG_DIFF.json',{k:dict(old=oldcfg.get(k),new=v) for k,v in cfg.items() if oldcfg.get(k)!=v})
 shutil.copy2(OLD/'SOURCE_CHECKPOINT_SHA256',RUN/'SOURCE_CHECKPOINT_SHA256')
 shutil.copytree(OLD/'tensorboard_comparison',RUN/'tensorboard_comparison')
 t=read(RUN/'tensorboard_comparison/CONFIGURATION.json');t['paths']={'B1':str(arm/'tensorboard')};t['aliases']={cfg['tensorboard_alias']:str(arm/'tensorboard')};write(RUN/'tensorboard_comparison/CONFIGURATION.json',t)
 worker=(OLD/'train_worker.sh').read_text().replace(str(OLD),str(RUN)).replace('--nproc_per_node=8','--nproc_per_node=4');(RUN/'train_worker.sh').write_text(worker)
 for mode in ['smoke','train','export','score','report']:
  text=(OLD/(mode+'.sbatch')).read_text().replace(str(OLD),str(RUN)).replace('--nproc_per_node=8','--nproc_per_node=4')
  if mode in ['smoke','train']:
   text=text.replace('#SBATCH --cpus-per-task=32','#SBATCH --cpus-per-task=16').replace('#SBATCH --mem=300G','#SBATCH --mem=192G').replace('#SBATCH --gres=gpu:8','#SBATCH --gres=gpu:4')
  text=text.replace('#SBATCH --partition=3090,4090,a6000','#SBATCH --partition=a6000\n#SBATCH --nodelist=3dimage-15')
  text=text.replace('#SBATCH --job-name=A2N_anchor1024_fresh4_', '#SBATCH --job-name=A2wide_A6000_4gpu_v2_')
  path=RUN/(mode+'.sbatch');path.write_text(text);subprocess.run(['bash','-n',str(path)],check=True)
 subprocess.run(['bash','-n',str(RUN/'train_worker.sh')],check=True)
 (RUN/'tests').mkdir()
 for name in ['test_stagea_four_gpu.py','test_stagea_next.py','test_stagea_next_protocol.py']:shutil.copy2(ROOT/'tests'/name,RUN/'tests'/name)
 files=sorted([*RUN.joinpath('source').rglob('*.py'),*RUN.joinpath('siu3r_protocol').glob('*.py'),*RUN.joinpath('tests').glob('*.py'),*RUN.glob('*.sbatch'),RUN/'train_worker.sh',arm/'configuration.json',RUN/'SOURCE_CHECKPOINT_SHA256',RUN/'tensorboard_comparison/CONFIGURATION.json'])
 for p in files:
  if p.suffix=='.py':ast.parse(p.read_text())
 (RUN/'SOURCE_SHA256SUMS').write_text(''.join(digest(p)+'  '+str(p.relative_to(RUN))+'\n' for p in files));subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=RUN,stdout=subprocess.DEVNULL,check=True)
 write(RUN/'PREPARED.json',dict(status='PREPARED_NOT_SUBMITTED',world_size=4,accumulation=2,global_batch=8,node='3dimage-15',partition='a6000',gpus=4,epochs=4,updates=4172,model_implementation_unchanged=True,initialization_factory_unchanged=True,source_checkpoint=cfg['source_checkpoint'],source_sha256=cfg['source_sha256'],failed_attempt_modified=False,gpu_smoke='PENDING'))
 print(RUN)
if __name__=='__main__':main()
