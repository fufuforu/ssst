"""Exercise cumulative completion auditing with four actual rank names."""
import unittest
from pathlib import Path
from unittest.mock import patch
from stagea_next.runtime import validate_completion
class ReceiptTests(unittest.TestCase):
 def test_four_rank_completion_and_reject_eight_rank_mismatch(self):
  cfg=dict(world_size=4,cumulative_epochs=4,cumulative_updates=4172,camera_protocol='fixed')
  def read(path):
   name=Path(path).name
   if 'rank' in name:
    rank=int(name.split('rank')[1][:2])
    if rank>=4:raise FileNotFoundError(name)
   if name=='TRAINING_COMPLETE.json':return dict(status='PASSED',full_updates=4172,progress=dict(epoch=4,update_in_epoch=0,full_updates=4172),camera_protocol='fixed')
   if name.startswith('UPDATE_AUDIT'):return dict(status='PASSED',DDP_replicas_equal=True,frozen_versions_equal=True,required_changed={'native':True,'understanding':True})
   if name.startswith('FROZEN_ENDPOINT'):return dict(status='PASSED',contents_equal=True)
   if name.startswith('ISOLATION'):return dict(status='PASSED')
   if name.startswith('GT_CAMERA_CONTRACT'):return dict(protocol='fixed',**{k:False for k in ['GT_Context_pose_used_for_generation','Target_pose_used_for_generation','Target_RGB_used_for_generation','GT_depth_used_for_generation','GT_baseline_alignment']})
   if name=='OPTIMIZER_ENDPOINT_AUDIT.json':return dict(finite=True,reconstruction_steps=4172)
   raise AssertionError(name)
  with patch('stagea_next.runtime.read',side_effect=read):
   validate_completion(Path('/engineering_fixture'),cfg)
   with self.assertRaises(FileNotFoundError):validate_completion(Path('/engineering_fixture'),dict(cfg,world_size=8))
if __name__=='__main__':unittest.main()
