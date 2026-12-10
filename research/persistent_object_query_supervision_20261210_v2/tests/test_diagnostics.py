import unittest
import torch
from persistent_diagnostics import StateDiagnostics

class DiagnosticsTests(unittest.TestCase):
    def fixture(self,kept=True):
        classes=torch.full((1,1,4,21),-10.);classes[0,0,:2,2]=10;classes[0,0,2,0]=10;classes[0,0,3,1]=10
        masks=torch.zeros(1,1,4,1,2);masks[:,:,:2]=1
        out=dict(class_logits=classes,local_render=dict(masks=masks,alpha=torch.ones(1,1,1,1,2)),local_prediction=dict(kept=torch.tensor([kept,kept,False,False])),query_valid=torch.ones(1,1,4,dtype=torch.bool),query_support=[dict(stuff_indices=(2,3))],global_ids=torch.tensor([0,1,-1,-1]))
        return out,torch.full((1,2),2),torch.ones(1,2,dtype=torch.long)
    def test_duplicate_births_do_not_inflate_NEW_recall(self):
        out,sem,ins=self.fixture();d=StateDiagnostics();d.add(out,sem,ins,None);r=d.result()
        self.assertEqual(r['ratios']['NEW_recall'],1.);self.assertEqual(r['ratios']['NEW_precision'],.5)
        self.assertEqual(r['persistent_states_per_GT'],{'1':2})
    def test_empty_prediction_is_zero_AP_not_missing(self):
        out,sem,ins=self.fixture(False);d=StateDiagnostics();d.add(out,sem,ins,None);r=d.result()
        self.assertEqual(r['mask_AP'],0.);self.assertEqual(r['ratios']['instance_recall50'],0.)

if __name__=='__main__':unittest.main()
