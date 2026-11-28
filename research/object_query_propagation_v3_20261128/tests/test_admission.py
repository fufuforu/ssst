import unittest,importlib.util
import torch
from b2.admission import ObjectGuidedAdmission
from b2.config import AdmissionConfig

class SharedAdmission(unittest.TestCase):
    def test_identity_mapping_equivalence_and_types(self):
        spec=importlib.util.spec_from_file_location('old_admission','/space/mawb/object_tracking_formal4ep_1024_20261128/b2/admission.py')
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        c=AdmissionConfig(association_min=.55,association_margin=.1)
        g=torch.zeros(1,64,23);g[...,3]=.5;g[...,4:7]=.01;g[...,7]=1
        g[0,:,0]=torch.arange(64)*.02
        cm=torch.zeros(1,64,5)
        cm[0,:16,0]=.9;cm[0,16:32,1]=.9;cm[0,32:48,3]=.9;cm[0,48:]=.2
        hm=cm.clone();hist=g.clone();hist[0,:,0]-=.005
        kind=torch.tensor([0,1,3]);mass=torch.ones(1,64,1)
        expected,es=old.ObjectGuidedAdmission(c)(g,hist,cm,hm,torch.tensor([0,1,2]),kind,mass,16,101)
        actual,stats=ObjectGuidedAdmission(c)(g,hist,cm,hm,kind,mass,16,101)
        self.assertTrue(torch.equal(expected,actual))
        for key in ('novelty','token_novelty','kind'):torch.testing.assert_close(es[key],stats[key])
        self.assertEqual(stats['kind'].unique().tolist(),[0,1,2,3])

    def test_objects_independent_of_spatial_selection(self):
        import inspect
        self.assertNotIn('candidate_to_persistent',inspect.getsource(ObjectGuidedAdmission))
        self.assertNotIn('candidate_kind',inspect.signature(ObjectGuidedAdmission.__call__).parameters)

if __name__=='__main__':unittest.main()
