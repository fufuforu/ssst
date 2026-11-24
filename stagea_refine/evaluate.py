"""Use the existing full official Context2/Novel4 export/scoring contract."""
import argparse,importlib.util,os,subprocess
from stagea_refine.common import *
def protocol(arm):
 path=RUN/arm/'siu3r_protocol/siu3r_protocol.py';spec=importlib.util.spec_from_file_location('refine_official_protocol',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['R1','R2'],required=True);ap.add_argument('--stage',choices=['export','score'],required=True);a=ap.parse_args();run=RUN/a.arm;out=run/'B1/siu3r'
 if a.stage=='export':
  done=read(run/'refiner_train/COMPLETE.json');assert done['status']=='PASSED' and done['updates']==1043
  target=out/'evaluation';target.mkdir(parents=True,exist_ok=False)
  env=dict(os.environ,SP_REFERENCE_MANIFEST=str(ROOT/'experiments/qpanchor1_instok_numericfix_20261102_v4/reference_manifest.json'),SP_ARM='B1')
  subprocess.run([PYTHON,'-m','torch.distributed.run','--standalone','--nproc_per_node=4','--',str(run/'siu3r_protocol/export_original.py'),str(run/'B1'),str(target)],env=env,cwd=ORIGINAL/'model_code',check=True)
  receipt=read(target/'export_complete.json');assert receipt['windows']==1860 and receipt['parameter_updates']==0
  write(out/'EXPORT_COMPLETE.json',dict(status='PASSED',windows=1860,parameter_updates=0,base_sha256=CHECKPOINT_SHA,refiner_sha256=sha(run/'refiner_train/checkpoint_final.pt'),refine_steps=1))
 else:
  protocol(a.arm).score(run,'B1');p=out/'RESULTS.json';r=read(p);r.update(frozen_base_epochs=4,refiner_training_epochs=1,base_parameter_updates=0,refine_steps=1,understanding_condition=a.arm=='R2',frozen_base_sha256=CHECKPOINT_SHA);write(p,r)
if __name__=='__main__':main()
