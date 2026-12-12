"""Admission before remaining training: metrics first, then causal long streams."""
import hashlib,json,runpy,subprocess,sys,traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from admission_checks import metric_admission

def write(value):
    path=ROOT/'ADMISSION_RESULT.json';tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def main():
    policy=json.loads((ROOT/'ADMISSION_POLICY.json').read_text());source=Path(policy['source_root'])
    for row in json.loads((ROOT/'AUDIT_SNAPSHOT.json').read_text())['files']:
        assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['sha256'],row['path']
    cpu=json.loads((ROOT/'CPU_AUDIT.json').read_text());assert cpu['status']=='PASS'
    assert hashlib.sha256((source/'CODE_SNAPSHOT.json').read_bytes()).hexdigest()==cpu['source_code_seal_sha256']
    runpy.run_path(str(source/'verify_snapshot.py'),run_name='__main__')
    gate=json.loads((source/'gates/GATE_JOB_RECEIPT.json').read_text())
    assert gate['status']=='COMPLETED' and str(gate['job_id'])==str(policy['required_GPU_gate_job'])
    repair=json.loads((source/'gates/REPAIR_GPU_CHECK.json').read_text())
    assert repair['status']=='COMPLETED' and repair['validation_windows']==48 and repair['duplicate_commits']==0
    proof=json.loads((source/'RESUME_PROVENANCE.json').read_text())
    assert repair['checkpoint_sha256']==proof['checkpoint_sha256']
    assert hashlib.sha256(Path(proof['checkpoint']).read_bytes()).hexdigest()==proof['checkpoint_sha256']
    baseline=json.loads((source/policy['baseline_file']).read_text());candidate=json.loads((source/policy['candidate_file']).read_text())
    plan=json.loads((source/'PLAN.json').read_text());assert candidate['indices']==plan['validation']['indices']
    decision=metric_admission(policy,baseline,candidate)
    if not decision['admitted'] and not policy.get('run_engineering_checks_after_metric_block',False):
        write(dict(status='BLOCKED_EARLY_REGRESSION',decision=decision,remaining_training_held=True,
            long_sequence_check='NOT_RUN_AFTER_METRIC_BLOCK',optimizer_updates_added=0))
        print('Early regression: remaining training stays on hold',flush=True);return
    sys.path[:0]=[str(source),str(source/'source'),str(source/'evaluation')]
    import torch
    from common import load
    from persistent_checkpoint import restore
    from persistent_sequence_evaluate import evaluate_sequences
    model=load('P1b','cuda',trained=False)
    optimizer=torch.optim.AdamW(model.objects.persistent_state.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=.05)
    assert restore(model,proof['checkpoint'],optimizer,rng=True)==100
    for state in optimizer.state.values():
        assert int(state['step'])==100
        for key in ('exp_avg','exp_avg_sq'):
            assert state[key].is_cuda and torch.isfinite(state[key]).all()
    digest=hashlib.sha256()
    for name,value in model.objects.persistent_state.state_dict().items():
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    assert digest.hexdigest()==candidate['updater_sha256']
    before={k:v.detach().cpu().clone() for k,v in model.objects.persistent_state.state_dict().items()}
    original=model.step;frames=0
    def checked(image):
        nonlocal frames
        out=original(image);frames+=1
        for key in ('object_tokens','class_logits','token_membership','gaussian_membership'):assert torch.isfinite(out[key]).all(),key
        kept=out['local_prediction']['kept'];ids=out['global_ids'][kept]
        assert ids.unique().numel()==ids.numel() and bool(((ids>=0)&(ids<model.c.id_slots)).all())
        assert set(model.objects.persistent_state.memory.states)==model.memory.used
        assert sum(len(r['tokens']) for r in model.scene_records)==model.time*model.c.tokens_per_frame
        return out
    model.step=checked
    try:
        sequence=evaluate_sequences(model,ROOT,'P1b',100)
        assert sequence['status']=='COMPLETED' and len(sequence['reports'])==6
        assert all(row['split']=='stageA' for row in sequence['reports'])
        assert sorted({r['length'] for r in sequence['reports']})==[4,8,16]
        for row in sequence['reports']:
            counts=row['diagnostics']['counts']
            assert counts['duplicate_commits']==counts['unobserved_changed']==counts['unobserved_deleted']==0
        assert frames==56
        assert all(torch.equal(value,model.objects.persistent_state.state_dict()[name].detach().cpu()) for name,value in before.items())
    finally:model.step=original;model.reset()
    blocked=not decision['admitted']
    audit_only=policy.get('audit_only',False)
    status='BLOCKED_EARLY_REGRESSION' if blocked else ('PASS_AUDIT_ONLY' if audit_only else 'PASS')
    write(dict(status=status,decision=decision,long_sequence_check='PASS',RGB_only_frames=frames,
        state_and_token_invariants_verified=True,step100_optimizer_and_RNG_GPU_restore_verified=True,
        optimizer_updates_added=0,remaining_training_held=blocked or audit_only,
        resume_job_cancelled=policy.get('resume_job_cancelled_after_early_block',False)))
    if not blocked and not audit_only:
        subprocess.run(['scontrol','release',str(policy['resume_job'])],check=True)
        print('Pipeline admission passed; remaining training released',flush=True)
    else:print('Engineering audit completed; no further training released',flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        write(dict(status='TECHNICAL_BLOCK',remaining_training_held=True,optimizer_updates_added=0,traceback=traceback.format_exc()))
        raise
