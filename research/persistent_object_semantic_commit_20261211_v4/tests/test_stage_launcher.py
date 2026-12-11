"""Dependency-stage safety contracts use temporary fixtures, never live jobs."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='launcher_test_',dir=str(ROOT/'runtime/tmp'))
        self.root=Path(self.temporary.name);(self.root/'gates').mkdir()
        spec=importlib.util.spec_from_file_location('isolated_stage',ROOT/'run_short_stage.py')
        self.module=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.module);self.module.ROOT=self.root
        (self.root/'payload.py').write_text('sealed\n')
        (self.root/'verify_snapshot.py').write_bytes((ROOT/'verify_snapshot.py').read_bytes())
        seal=dict(files=[dict(path='payload.py',sha256=hashlib.sha256((self.root/'payload.py').read_bytes()).hexdigest())])
        self.write('CODE_SNAPSHOT.json',seal);self.write('SHORT_TRAIN_SNAPSHOT.json',seal)
        self.write('SUBMITTED.json',dict(job_id='123',code_snapshot_sha256=hashlib.sha256((self.root/'CODE_SNAPSHOT.json').read_bytes()).hexdigest()))
        self.write('gates/GATE_JOB_RECEIPT.json',dict(status='COMPLETED',job_id='123',variants={v:0 for v in self.module.VARIANTS}))
        for variant in self.module.VARIANTS:
            gate=dict(status='GATE_PASSED',variant=variant,steps=[1,2,3],component_gradients_verified={k:True for k in ('classification','mask_bce','mask_dice','id_prediction','production_id_prediction')},duplicate_commits=0,frozen_sha256='same',deterministic_algorithms=True,checks=dict(same_path_rgb_repeat_exact=True))
            gate.update({k:True for k in ('checkpoint_restored_into_fresh_updater','optimizer_restored','RGB_roundtrip_verified','training_inference_transition_parity','original_parameters_frozen')})
            self.write('gates/'+variant+'_GPU_GATE.json',gate)
    def write(self,name,value):(self.root/name).write_text(json.dumps(value))
    def tearDown(self):self.temporary.cleanup()
    def test_success_receipts_accept(self):self.module.verify_gate()
    def test_failed_parent_blocks(self):
        value=json.loads((self.root/'gates/GATE_JOB_RECEIPT.json').read_text());value['status']='FAILED';self.write('gates/GATE_JOB_RECEIPT.json',value)
        with self.assertRaises(RuntimeError):self.module.verify_gate()
    def test_repeat_unverified_blocks(self):
        name='gates/'+self.module.VARIANTS[0]+'_GPU_GATE.json'
        value=json.loads((self.root/name).read_text());value['checks']['same_path_rgb_repeat_exact']=False;self.write(name,value)
        with self.assertRaises(RuntimeError):self.module.verify_gate()
    def test_source_mutation_blocks(self):
        (self.root/'payload.py').write_text('mutated\n')
        with self.assertRaises(AssertionError):self.module.verify_gate()
    def test_reused_report_mutation_blocks(self):
        self.write('cached.json',dict(status='COMPLETED'))
        self.write('EVALUATION_REUSE.json',dict(files=[dict(path='cached.json',sha256=hashlib.sha256((self.root/'cached.json').read_bytes()).hexdigest())]))
        self.module.verify_gate()
        self.write('cached.json',dict(status='CHANGED'))
        with self.assertRaises(RuntimeError):self.module.verify_gate()

if __name__=='__main__':unittest.main()
