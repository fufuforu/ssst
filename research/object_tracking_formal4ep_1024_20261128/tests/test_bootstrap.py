import unittest
import torch
from b2.config import Config
from b2.bootstrap import proposal_labels,supervision,schedule_weight
from b2.objects import Understanding


class Bootstrap(unittest.TestCase):
    def test_bootstrap_schedule_turns_off_and_stays_off_after_resume(self):
        c=Config()
        self.assertEqual(schedule_weight(0,128,c),1)
        self.assertEqual(schedule_weight(31,128,c),1)
        self.assertEqual(schedule_weight(32,128,c),1)
        self.assertEqual(schedule_weight(64,128,c),.5)
        self.assertEqual(schedule_weight(96,128,c),0)
        self.assertEqual(schedule_weight(127,128,c),0)

    def setUp(self):
        self.c=Config(max_objects=3,dim=16,semantic_dim=16,decoder_dim=16,identity_dim=4,heads=2,
                      bootstrap_min_pixels=2)
        self.module=Understanding(self.c)

    def test_labels_ignore_untrained_class_scores_and_reject_mixed_duplicate_masks(self):
        sem=torch.full((8,8),2);inst=torch.ones(8,8,dtype=torch.long)*42
        inst[:,4:]=99
        first=torch.zeros(8,8,dtype=torch.bool);first[:,:4]=True
        mixed=torch.ones_like(first)
        labels=proposal_labels([first,first.clone(),mixed],[0,1,2],sem,inst,self.c)
        self.assertEqual(list(labels),[0]);self.assertEqual(labels[0]['instance_id'],42)

    def test_auxiliary_matching_and_fusion_have_gradients_when_predicted_matching_is_empty(self):
        sem=torch.full((8,8),2);inst=torch.ones(8,8,dtype=torch.long)*42
        labels=proposal_labels([torch.ones(8,8,dtype=torch.bool)],[0],sem,inst,self.c)
        bank={};history=set()
        a=self.module.empty_objects('cpu');b=self.module.empty_objects('cpu')
        for obj in (a,b):
            for name in obj.__dataclass_fields__:setattr(obj,name,getattr(obj,name)[:,:1].clone())
            obj.object_confidence.zero_() # inference candidate confidence gate fails
        before=b.object_queries.clone()
        first_match,first_fuse,m1=supervision(self.module,dict(candidate_objects=a),labels,bank,history,None,self.c)
        self.assertEqual(m1['true_new_labels'],1)
        match,fuse,m2=supervision(self.module,dict(candidate_objects=b),labels,bank,{42},None,self.c)
        self.assertEqual(m2['positive_pairs'],1)
        (first_match+match+fuse).backward()
        self.assertGreater(float(self.module.fusion.weight_ih.grad.abs().sum()),0)
        self.assertGreater(float(self.module.affinity[-1].weight.grad.abs().sum()),0)
        torch.testing.assert_close(before,b.object_queries)
        self.assertFalse(bool(b.active_mask.any())) # no GT-driven birth or state update

    def test_previously_seen_missing_proposal_is_not_a_true_new_label(self):
        current=self.module.empty_objects('cpu')
        labels={0:dict(instance_id=42,category=0)}
        match,fuse,metrics=supervision(self.module,dict(candidate_objects=current),labels,{}, {42},None,self.c)
        self.assertEqual(metrics['true_new_labels'],0)
        self.assertEqual(metrics['missing_label_history'],1)
        self.assertEqual(float(match),0)

    def test_bfloat16_forward_queries_enter_fp32_auxiliary_loss(self):
        first=self.module.empty_objects('cpu');second=self.module.empty_objects('cpu')
        first=first.map(lambda v:v.bfloat16() if v.is_floating_point() else v)
        second=second.map(lambda v:v.bfloat16() if v.is_floating_point() else v)
        first.object_queries.retain_grad();second.object_queries.retain_grad()
        labels={0:dict(instance_id=42,category=0)};bank={}
        a,_,_=supervision(self.module,dict(candidate_objects=first),labels,bank,set(),None,self.c)
        b,fuse,metrics=supervision(self.module,dict(candidate_objects=second),labels,bank,{42},None,self.c)
        self.assertEqual(b.dtype,torch.float32);self.assertEqual(fuse.dtype,torch.float32)
        self.assertEqual(metrics['positive_pairs'],1)
        (a+b+fuse).backward()
        self.assertGreater(float(self.module.fusion.weight_ih.grad.abs().sum()),0)
        self.assertGreater(float(first.object_queries.grad.abs().sum()),0)
        self.assertGreater(float(second.object_queries.grad.abs().sum()),0)

    def test_future_frame_does_not_change_earlier_labels(self):
        sem=torch.full((8,8),2);inst=torch.ones(8,8,dtype=torch.long)*42
        masks=[torch.ones(8,8,dtype=torch.bool)]
        first=proposal_labels(masks,[0],sem,inst,self.c)
        future=inst.clone().fill_(99)
        self.assertEqual(first,proposal_labels(masks,[0],sem,inst,self.c))
        self.assertNotEqual(first,proposal_labels(masks,[0],sem,future,self.c))


if __name__=='__main__':unittest.main()
