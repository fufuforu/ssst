import inspect
import unittest
from unittest.mock import patch
import torch
from tests.test_model import fixture
from b2.bootstrap import proposal_labels
from b2.losses import detection_loss,matching_loss,understanding_loss


class KnownKProtocol(unittest.TestCase):
    def test_full_scene_gt_assignment_never_selects_inactive_slot(self):
        model=fixture();out,_=model.step(torch.rand(1,3,8,8),torch.tensor([[8.,8.,4.,4.]]))
        pred=out['full'];pred['active_mask'][:]=False;pred['active_mask'][0,1]=True
        camera=torch.eye(4)[None,None];k=torch.tensor([[[8.,8.,4.,4.]]])
        render=model.render(pred,camera,k)
        truth=dict(semantic=torch.full((1,8,8),2,dtype=torch.long),instance=torch.full((1,8,8),42,dtype=torch.long))
        loss,mapping,_=understanding_loss(pred,render,truth,[0],torch.tensor([42]))
        self.assertEqual(mapping,{1:42})
        self.assertTrue(torch.isfinite(loss))

    def test_known_intrinsics_but_no_gt_poses_in_generation_api(self):
        model=fixture()
        self.assertEqual(list(inspect.signature(model.step).parameters),['image','k','state','update'])
        self.assertEqual(list(inspect.signature(model.forward).parameters),['images','intrinsics','update'])
        k=torch.tensor([[8.,8.,4.,4.]])
        with torch.no_grad():
            out,state=model.step(torch.rand(1,3,8,8),k)
        self.assertEqual(out['full']['intrinsics'].shape,(1,4))
        self.assertTrue(torch.isfinite(out['full']['intrinsics']).all())
        torch.testing.assert_close(out['full']['intrinsics'],k)
        torch.testing.assert_close(out['full']['c2w'],torch.eye(4)[None])

    def test_detection_supervision_updates_objectness_without_birth_gate(self):
        model=fixture();out,_=model.step(torch.rand(1,3,8,8),torch.tensor([[8.,8.,4.,4.]]))
        out['candidate_objects'].object_confidence.zero_()
        truth=dict(semantic=torch.full((1,8,8),2,dtype=torch.long),instance=torch.full((1,8,8),42,dtype=torch.long))
        labels=proposal_labels(out['source_masks'],out['solo']['mask_indices'],truth['semantic'][0],truth['instance'][0],model.c)
        loss,metrics=detection_loss(model.understanding,out,labels,truth,0,model.c)
        loss.backward()
        self.assertGreater(metrics['positive_labels'],0)
        self.assertGreater(float(model.understanding.detection.weight.grad.abs().sum()),0)

    def test_low_predicted_confidence_does_not_remove_gt_birth_supervision(self):
        model=fixture();out,_=model.step(torch.rand(1,3,8,8),torch.tensor([[8.,8.,4.,4.]]))
        out['matching']['reliable'][:]=False
        loss,metrics=matching_loss(out,{0:42},{},set(),torch.tensor([42]))
        self.assertEqual(metrics['matching_total'],1)
        loss.backward()
        self.assertGreater(float(model.understanding.birth.bias.grad.abs().sum()),0)


if __name__=='__main__':unittest.main()
