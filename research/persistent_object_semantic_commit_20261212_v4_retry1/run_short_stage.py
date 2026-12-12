"""Finite Slurm dependency stages; no polling and no changes to sealed model code."""
import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
VARIANTS=('P1b',)

def read(path):
    return json.loads(path.read_text())

def verify_gate():
    proof_path=ROOT/'RESUME_PROVENANCE.json'
    if proof_path.exists():
        proof=read(proof_path);repair=read(ROOT/'gates/REPAIR_GPU_CHECK.json')
        if repair['status']!='COMPLETED' or repair['restored_step']!=100 or repair['validation_windows']!=48 or repair['duplicate_commits']!=0:
            raise RuntimeError('Repair validation did not pass')
        if repair['checkpoint_sha256']!=proof['checkpoint_sha256']:raise RuntimeError('Repair checkpoint mismatch')
        if hashlib.sha256(Path(proof['checkpoint']).read_bytes()).hexdigest()!=proof['checkpoint_sha256']:
            raise RuntimeError('Resume checkpoint changed')
    reuse=ROOT/'EVALUATION_REUSE.json'
    if reuse.exists():
        for row in read(reuse)['files']:
            if hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()!=row['sha256']:
                raise RuntimeError('Reused evaluation changed: '+row['path'])
    submitted=read(ROOT/'SUBMITTED.json')
    gate_job=str(submitted['job_id'])
    if hashlib.sha256((ROOT/'CODE_SNAPSHOT.json').read_bytes()).hexdigest()!=submitted['code_snapshot_sha256']:
        raise RuntimeError('Gate source seal changed')
    runpy.run_path(str(ROOT/'verify_snapshot.py'),run_name='__main__')
    for row in read(ROOT/'SHORT_TRAIN_SNAPSHOT.json')['files']:
        if hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()!=row['sha256']:
            raise RuntimeError('Short-training launcher seal changed: '+row['path'])
    receipt=read(ROOT/'gates/GATE_JOB_RECEIPT.json')
    if receipt['status']!='COMPLETED' or str(receipt['job_id'])!=gate_job:raise RuntimeError('Gate job did not complete successfully')
    if set(receipt['variants'])!=set(VARIANTS) or any(receipt['variants'][v]!=0 for v in VARIANTS):raise RuntimeError('A variant gate failed')
    hashes=set()
    for variant in VARIANTS:
        gate=read(ROOT/'gates'/(variant+'_GPU_GATE.json'))
        if gate['status']!='GATE_PASSED' or gate['variant']!=variant or len(gate['steps'])!=3:raise RuntimeError('Invalid variant gate: '+variant)
        if not all(gate['component_gradients_verified'].get(k,False) for k in ('classification','mask_bce','mask_dice','id_prediction','production_id_prediction')):
            raise RuntimeError('Missing component gradient: '+variant)
        for field in ('checkpoint_restored_into_fresh_updater','optimizer_restored','RGB_roundtrip_verified','training_inference_transition_parity','original_parameters_frozen'):
            if gate[field] is not True:raise RuntimeError('Unverified '+field+': '+variant)
        if gate.get('deterministic_algorithms') is not True or gate.get('checks',{}).get('same_path_rgb_repeat_exact') is not True:
            raise RuntimeError('Deterministic repeat control unverified: '+variant)
        if gate['duplicate_commits']!=0:raise RuntimeError('Duplicate commits in gate')
        hashes.add(gate['frozen_sha256'])
    if len(hashes)!=1:raise RuntimeError('Variant initialization/frozen hashes differ')

def baseline():
    from common import load,write
    from persistent_evaluate import evaluate
    from persistent_sequence_evaluate import evaluate_sequences
    receipt=ROOT/'evaluation/BASELINE_COMPLETE.json'
    if receipt.exists():
        done=read(receipt)
        if done['status']!='COMPLETED':raise RuntimeError('Existing baseline is incomplete')
        for suffix in ('stageA_valid','holdout_valid','sequences'):
            if read(ROOT/'evaluation'/('P0_step000_'+suffix+'.json'))['status']!='COMPLETED':raise RuntimeError('Baseline result missing')
        print('Existing complete P0 baseline retained',flush=True);return
    plan=read(ROOT/'PLAN.json');model=load('P0','cuda',trained=False)
    try:
        evaluate(model,ROOT,'P0',0,plan['validation']['indices'],'stageA_valid')
        evaluate(model,ROOT,'P0',0,plan['independent_holdout']['indices'],'holdout_valid')
        evaluate_sequences(model,ROOT,'P0',0)
        write(receipt,dict(status='COMPLETED',variant='P0',step=0,stageA_windows=48,holdout_windows=12,job_id=os.environ.get('SLURM_JOB_ID')))
    finally:model.reset()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',required=True,choices=('baseline',)+VARIANTS+('summary',))
    args=parser.parse_args();verify_gate()
    if args.stage=='baseline':baseline()
    elif args.stage=='summary':
        for variant in VARIANTS:
            done=read(ROOT/'run'/variant/'COMPLETE.json')
            if done['status']!='COMPLETED' or done['updates']!=500:raise RuntimeError('Short training incomplete: '+variant)
        runpy.run_path(str(ROOT/'summarize_results.py'),run_name='__main__')
    else:
        if read(ROOT/'evaluation/BASELINE_COMPLETE.json')['status']!='COMPLETED':raise RuntimeError('Shared P0 baseline not ready')
        proof=read(ROOT/'RESUME_PROVENANCE.json')
        subprocess.run([sys.executable,str(ROOT/'persistent_train.py'),'--branch',str(ROOT),'--variant',args.stage,'--resume',proof['checkpoint']],check=True,cwd=ROOT)

if __name__=='__main__':main()
