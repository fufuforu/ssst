import unittest
from unittest.mock import patch
from streamid.persistent_state import observation_routes
from streamid.config import Config
from history_contract import run_contract
class HistoryContractTests(unittest.TestCase):
    def test_both_arms_exercise_real_update_and_gradient_paths(self):
        c=Config(feature_dim=16,reconstruction_dim=16,object_dim=16,object_heads=4,object_layers=1,object_superpoint_dim=8,id_feature_dim=8,id_slots=8,children=2,checkpoint_blocks=False)
        reports=[run_contract(c,a) for a in 'BC']
        for x in reports:self.assertEqual(x['status'],'PASS')
        self.assertEqual(reports[0]['observed_output_checksum'],reports[1]['observed_output_checksum'])
    def test_contract_rejects_a_broken_update_route(self):
        c=Config(feature_dim=16,reconstruction_dim=16,object_dim=16,object_heads=4,object_layers=1,object_superpoint_dim=8,id_feature_dim=8,id_slots=8,children=2,checkpoint_blocks=False)
        def broken(*args,**kwargs):
            result=observation_routes(*args,**kwargs)
            result['groups']={}
            return result
        with patch('streamid.persistent_decoder.observation_routes',side_effect=broken):
            with self.assertRaises(AssertionError):run_contract(c,'B')
if __name__=='__main__':unittest.main()
