"""Report-only overlay; execute the GPU-verified model/loss/training source intact."""
import argparse
import hashlib
import importlib.util
import json
import runpy
import sys
from pathlib import Path

FIX=Path(__file__).resolve().parent
SOURCE=FIX.parent

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module

def verify():
    seal=json.loads((FIX/'OVERLAY_SNAPSHOT.json').read_text())
    for row in seal['files']:
        if hashlib.sha256((FIX/row['path']).read_bytes()).hexdigest()!=row['sha256']:raise RuntimeError('Reporting overlay changed: '+row['path'])
    provenance=json.loads((FIX/'PASSED_GATE_PROVENANCE.json').read_text())
    if hashlib.sha256((SOURCE/'CODE_SNAPSHOT.json').read_bytes()).hexdigest()!=provenance['source_code_seal_sha256']:raise RuntimeError('GPU-verified source seal changed')
    for name,sha in provenance['receipts'].items():
        if hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()!=sha:raise RuntimeError('GPU gate receipt changed')
    patch=json.loads((FIX/'PATCH.json').read_text())
    original=(SOURCE/patch['source_file']).read_text()
    if hashlib.sha256(original.encode()).hexdigest()!=patch['source_sha256']:raise RuntimeError('Original report source changed')
    for old,new in patch['replacements']:
        if original.count(old)!=1:raise RuntimeError('Unexpected reporting source')
        original=original.replace(old,new)
    if original!=(FIX/patch['patched_file']).read_text():raise RuntimeError('Overlay exceeds declared output-only patch')
    launcher=load_module('verified_short_launcher',SOURCE/'run_short_stage.py');launcher.verify_gate()
    return launcher

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',required=True,choices=('baseline','P1a','P1b','P2a','P2b','summary'))
    args=parser.parse_args();sys.path[:0]=[str(FIX),str(SOURCE),str(SOURCE/'source'),str(SOURCE/'evaluation')]
    launcher=verify()
    if args.stage=='summary':
        sys.argv=[str(SOURCE/'run_short_stage.py'),'--stage','summary'];launcher.main();return
    load_module('persistent_evaluate',FIX/'persistent_evaluate_fixed.py')
    if args.stage=='baseline':launcher.baseline()
    else:
        baseline=json.loads((SOURCE/'evaluation/BASELINE_COMPLETE.json').read_text())
        if baseline['status']!='COMPLETED':raise RuntimeError('Shared P0 baseline not complete')
        sys.argv=[str(SOURCE/'persistent_train.py'),'--branch',str(SOURCE),'--variant',args.stage]
        # In-process entry retains the explicit report-only module override.
        # Model, optimizer, RNG, losses and checkpoints use the original source.
        runpy.run_path(str(SOURCE/'persistent_train.py'),run_name='__main__')

if __name__=='__main__':main()
