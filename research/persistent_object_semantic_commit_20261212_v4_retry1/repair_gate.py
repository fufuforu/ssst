"""Three-step gate followed by the complete failed step100 validation."""
import gc,hashlib,json,runpy,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent

def main():
    sys.argv=[str(ROOT/'persistent_gpu_gate.py'),'--branch',str(ROOT),'--variant','P1b']
    runpy.run_path(str(ROOT/'persistent_gpu_gate.py'),run_name='__main__')
    gc.collect();torch.cuda.empty_cache()
    from common import load,write
    from persistent_checkpoint import restore
    from persistent_evaluate import evaluate
    proof=json.loads((ROOT/'RESUME_PROVENANCE.json').read_text())
    checkpoint=Path(proof['checkpoint'])
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==proof['checkpoint_sha256']
    model=load('P1b','cuda',trained=False);assert restore(model,checkpoint)==100
    original=model.step;calls=0;events=[];indices=json.loads((ROOT/'PLAN.json').read_text())['validation']['indices']
    def observed(image):
        nonlocal calls
        out=original(image);debug=out['assignment_debug'];calls+=1
        if debug['id_competition_rounds']>1:
            events.append(dict(index=indices[(calls-1)//2],frame=(calls-1)%2,**debug))
        return out
    model.step=observed
    try:
        report=evaluate(model,ROOT,'P1b',100,indices,'stageA_valid')
        assert report['status']=='COMPLETED' and report['windows']==48
        assert calls==2*len(indices), 'Repair gate requires a fresh complete RGB replay'
        write(ROOT/'gates/REPAIR_GPU_CHECK.json',dict(status='COMPLETED',checkpoint_sha256=proof['checkpoint_sha256'],restored_step=100,
            validation_windows=48,RGB_only=True,late_case_exercised=bool(events),late_competition_events=events,duplicate_commits=0,training_updates_added=0))
    finally:model.step=original;model.reset()

if __name__=='__main__':main()
