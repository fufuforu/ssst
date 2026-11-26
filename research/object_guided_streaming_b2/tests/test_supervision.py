# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch
import types
import torch
from b2.data import scopes,target_overlap
from b2.losses import sequence_loss
from tests.test_model import fixture


class LPIPS(torch.nn.Module):
    def forward(self,x,y):return (x-y).square().mean((1,2,3),keepdim=True)


class Supervision(unittest.TestCase):
    def test_prefix_has_no_future_or_step1_novel(self):
        valid=torch.tensor([True,False,True])
        self.assertEqual(scopes(0,valid),{'current':[0]})
        self.assertEqual(scopes(1,valid),{'current':[1],'history':[0],'novel':[4]})
        self.assertEqual(scopes(3,valid),{'current':[3],'history':[0,1,2],'novel':[4,6]})
    def test_overlap_uses_geometry_not_temporal_order(self):
        depth=torch.ones(2,1,16,16);camera=torch.eye(4).repeat(2,1,1)
        k=torch.tensor([16.,16.,8.,8.]).repeat(2,1)
        self.assertEqual(target_overlap(depth,camera,k,1,[0],.1,stride=2),1.)
        camera[1,0,3]=100
        self.assertEqual(target_overlap(depth,camera,k,1,[0],.1,stride=2),0.)
    def test_joint_loss_full_bptt_without_gt_in_forward(self):
        torch.manual_seed(7);model=fixture()
        images=torch.rand(1,4,3,8,8);k=torch.tensor([8.,8.,4.,4.]).repeat(1,4,1)
        outputs,state=model(images,k)
        semantic=torch.zeros(7,8,8,dtype=torch.long);instance=torch.zeros_like(semantic)
        semantic[:,:4,:4]=2;instance[:,:4,:4]=42
        cameras=torch.eye(4).repeat(7,1,1)
        truth=dict(rgb=torch.cat((images[0],images[0,:3])),semantic=semantic,instance=instance,
                   c2w=cameras,intrinsics=k[0,0].repeat(7,1),depth_m=torch.ones(7,1,8,8),novel_eligible=torch.ones(3,dtype=torch.bool))
        fake=types.ModuleType('native_scannet.core')
        fake.ssim_loss=lambda x,y:(x-y).square().mean()
        with patch.dict('sys.modules',{'native_scannet':types.ModuleType('native_scannet'),'native_scannet.core':fake}):
            loss,metrics=sequence_loss(model,outputs,dict(supervision=truth),LPIPS(),update=800,total_updates=1584)
        self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertNotIn('train/step1/recon/history_psnr',metrics)
        self.assertNotIn('train/step1/recon/novel_psnr',metrics)
        self.assertIn('train/step4/recon/novel_psnr',metrics)
        self.assertGreater(float(model.decoder.fc.weight.grad.abs().sum()),0)

    def test_empty_proposals_still_supervise_stuff_and_reconstruction(self):
        model=fixture();original=model.encoder.forward
        def empty(image,k):
            value=original(image,k);value['masks']=[];return value
        model.encoder.forward=empty
        images=torch.rand(1,4,3,8,8);k=torch.tensor([8.,8.,4.,4.]).repeat(1,4,1)
        outputs,state=model(images,k)
        truth=dict(rgb=torch.cat((images[0],images[0,:3])),semantic=torch.zeros(7,8,8,dtype=torch.long),
                   instance=torch.zeros(7,8,8,dtype=torch.long),c2w=torch.eye(4).repeat(7,1,1),
                   intrinsics=k[0,0].repeat(7,1),depth_m=torch.ones(7,1,8,8),novel_eligible=torch.ones(3,dtype=torch.bool))
        fake=types.ModuleType('native_scannet.core');fake.ssim_loss=lambda x,y:(x-y).square().mean()
        with patch.dict('sys.modules',{'native_scannet':types.ModuleType('native_scannet'),'native_scannet.core':fake}):
            loss,_=sequence_loss(model,outputs,dict(supervision=truth),LPIPS(),800,1584)
        self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertGreater(float(model.understanding.stuff.grad.abs().sum()),0)


if __name__=='__main__':unittest.main()
