import json,unittest
import numpy as np
from screen.metrics import Segmentation


class MetricsRecovery(unittest.TestCase):
    def test_stuff_does_not_require_zero_gt_instance(self):
        sem=np.zeros((1,4,4),dtype=np.int64);truth_instance=np.full_like(sem,77)
        metric=Segmentation();score=metric.add(sem,np.zeros_like(sem),sem,truth_instance,{})
        self.assertEqual(score['semantic_mIoU'],1.)
        self.assertEqual(score['panoptic_PQ'],1.)
    def test_void_prediction_on_stuff_is_zero_pq_not_nan(self):
        truth=np.ones((1,4,4),dtype=np.int64);instance=np.full_like(truth,91)
        metric=Segmentation();score=metric.add(truth*0+20,truth*0,truth,instance,{})
        self.assertEqual(score['panoptic_PQ'],0.)
        json.dumps(score,allow_nan=False)
    def test_no_labeled_pixels_is_undefined_not_fabricated(self):
        void=np.full((1,4,4),20);metric=Segmentation();score=metric.add(void,void*0,void,void*0,{})
        self.assertIsNone(score['semantic_mIoU']);self.assertIsNone(score['panoptic_PQ'])
        json.dumps(score,allow_nan=False)


if __name__=='__main__':unittest.main()
