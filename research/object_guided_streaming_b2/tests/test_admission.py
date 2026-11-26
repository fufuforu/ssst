# SPDX-License-Identifier: Apache-2.0
import unittest
import torch
from b2.admission import ObjectGuidedAdmission
from b2.config import AdmissionConfig


def gaussians(x):
    g=torch.zeros(1,len(x),23);g[0,:,0]=torch.tensor(x);g[...,2]=1
    g[...,3]=.8;g[...,4:7]=.005;g[...,7]=1
    return g


class Admission(unittest.TestCase):
    def test_first_frame_all_4096_tokens(self):
        g=gaussians(list(range(65536)))
        keep,stats=ObjectGuidedAdmission(AdmissionConfig())(g,None,torch.ones(1,65536,3),None,
                    torch.tensor([0]),torch.tensor([1]),torch.ones(1,65536,1))
        self.assertEqual(int(keep.sum()),4096)

    def test_existing_instances_do_not_reject_due_to_other_object(self):
        g=gaussians([0.]*16);h=gaussians([1.,0.])
        cm=torch.tensor([[[.99,.01,.01,.01]]]).repeat(1,16,1)
        hm=torch.tensor([[[.99,.01,.01,.01],[.01,.99,.01,.01]]])
        keep,_=ObjectGuidedAdmission(AdmissionConfig())(g,h,cm,hm,torch.tensor([0,1]),
                    torch.tensor([0,0]),torch.ones(1,16,1),update=200)
        self.assertTrue(bool(keep[0]))

    def test_new_object_still_checks_global_overlap(self):
        g=gaussians([0.]*16);h=gaussians([0.])
        cm=torch.tensor([[[.99,.01,.01]]]).repeat(1,16,1)
        hm=torch.tensor([[[.99,.01,.01]]])
        keep,_=ObjectGuidedAdmission(AdmissionConfig())(g,h,cm,hm,torch.tensor([0]),torch.tensor([1]),torch.ones(1,16,1))
        self.assertFalse(bool(keep[0]))

    def test_mixed_parent_keeps_small_contributing_novel_child(self):
        g=gaussians([0.]*15+[1.]);h=gaussians([0.])
        cm=torch.tensor([[[.99,.01,.01]]]).repeat(1,16,1)
        keep,_=ObjectGuidedAdmission(AdmissionConfig())(g,h,cm,cm[:,:1],torch.tensor([0]),torch.tensor([0]),torch.ones(1,16,1))
        self.assertTrue(bool(keep[0]))

    def test_huge_historical_scale_cannot_cover_distant_new_geometry(self):
        g=gaussians([1.]*16);h=gaussians([0.]);h[...,4:7]=1e6
        m=torch.tensor([[[.99,.01,.01]]]).repeat(1,16,1)
        keep,_=ObjectGuidedAdmission(AdmissionConfig())(g,h,m,m[:,:1],torch.tensor([0]),torch.tensor([0]),torch.ones(1,16,1))
        self.assertTrue(bool(keep[0]))

    def test_invisible_candidate_has_no_render_contribution(self):
        g=gaussians([1.]*16);h=gaussians([0.])
        m=torch.tensor([[[.99,.01,.01]]]).repeat(1,16,1)
        keep,_=ObjectGuidedAdmission(AdmissionConfig())(g,h,m,m[:,:1],torch.tensor([0]),torch.tensor([0]),torch.zeros(1,16,1))
        self.assertFalse(bool(keep[0]))


if __name__=='__main__':unittest.main()
