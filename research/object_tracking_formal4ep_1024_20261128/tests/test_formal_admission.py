import importlib.util, unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('policy',Path(__file__).parents[1]/'b2/run_policy.py')
policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)
class FormalAdmission(unittest.TestCase):
    def test_default_requires_short(self):
        with self.assertRaises(ValueError):policy.validate_formal_receipts({'status':'PASSED'},{'status':'FAILED'})
    def test_explicit_waiver_accepts_failed_quality(self):
        policy.validate_formal_receipts({'status':'PASSED'},{'status':'FAILED'},True)
    def test_waiver_keeps_gpu_preflight(self):
        for receipt in [None,{'status':'FAILED'}]:
            with self.assertRaises(ValueError):policy.validate_formal_receipts(receipt,{'status':'PASSED'},True)
    def test_default_accepts_passed_receipts(self):
        policy.validate_formal_receipts({'status':'PASSED'},{'status':'PASSED'})
    def test_final_only_cadence(self):
        self.assertFalse(policy.checkpoint_due(1015,4060,True,False,True))
        self.assertEqual(policy.validation_due(1015,4060,True,False,True,100),(False,False))
        self.assertTrue(policy.checkpoint_due(4060,4060,True,False,True))
        self.assertEqual(policy.validation_due(4060,4060,True,False,True,100),(False,True))
if __name__=='__main__':unittest.main()
