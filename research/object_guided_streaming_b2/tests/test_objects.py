# SPDX-License-Identifier: Apache-2.0
import unittest
import torch
from b2.config import Config
from b2.objects import Understanding
from b2.losses import matching_loss


class Objects(unittest.TestCase):
    def setUp(self):
        self.c=Config(max_objects=3,dim=16,semantic_dim=16,decoder_dim=16,identity_dim=4,heads=2)
        self.model=Understanding(self.c)
    def test_empty_candidates_preserve_invisible_history_exactly(self):
        old=self.model.empty_objects('cpu');old.active_mask[0,0]=True;old.object_ids[0,0]=0
        candidate=self.model.empty_objects('cpu')
        for name in candidate.__dataclass_fields__:setattr(candidate,name,getattr(candidate,name)[:,:0])
        new,info=self.model.match_and_fuse(old,candidate,None,None)
        for name in old.__dataclass_fields__:
            if name!='identity_embeddings':torch.testing.assert_close(getattr(old,name),getattr(new,name))
        self.assertEqual(info['overflow'],0)
    def test_full_slots_never_overwrite_persistent_ids(self):
        old=self.model.empty_objects('cpu');old.active_mask[:]=True;old.object_ids[0]=torch.arange(3)
        candidate=self.model.empty_objects('cpu');candidate.object_confidence[:]=1;candidate.centers[:]=100
        with torch.no_grad():self.model.birth.weight.zero_();self.model.birth.bias.fill_(20)
        new,info=self.model.match_and_fuse(old,candidate,None,None)
        self.assertEqual(info['overflow'],3)
        torch.testing.assert_close(old.object_ids,new.object_ids)
        torch.testing.assert_close(old.object_queries,new.object_queries)
    def test_missing_history_is_not_supervised_as_new(self):
        logits=torch.randn(1,1,4,requires_grad=True)
        old=self.model.empty_objects('cpu')
        out=dict(previous_objects=old,matching=dict(logits=logits,candidate_to_persistent=torch.tensor([-1]),
                  kind=torch.tensor([3]),overflow=0,birth_logits=logits[:,:,:1].squeeze(-1)),full=dict(active_mask=old.active_mask))
        loss,metrics=matching_loss(out,{0:42},{},{42},torch.tensor([42]))
        self.assertEqual(metrics['missing_history_object_count'],1)
        self.assertEqual(metrics['birth_gt'],0);self.assertEqual(metrics['matching_total'],0)
        loss.backward();self.assertEqual(float(logits.grad.abs().sum()),0.)

    def test_matching_and_fusion_gradients_without_new_tokens(self):
        old=self.model.empty_objects('cpu');old.active_mask[0,0]=True;old.object_ids[0,0]=0
        candidate=self.model.empty_objects('cpu')
        for name in candidate.__dataclass_fields__:setattr(candidate,name,getattr(candidate,name)[:,:1])
        candidate.object_confidence[:]=1
        with torch.no_grad():
            self.model.birth.weight.zero_();self.model.birth.bias.fill_(-2)
            self.model.affinity[-1].weight.zero_();self.model.affinity[-1].bias.fill_(2)
        new,info=self.model.match_and_fuse(old,candidate,None,None)
        self.assertEqual(int(info['kind'][0]),0)
        # No token admission enters this function. Fusion still updates query0.
        loss=new.object_queries.square().sum()+torch.nn.functional.cross_entropy(info['logits'][0],torch.tensor([0]))
        loss.backward()
        self.assertGreater(float(self.model.fusion.weight_ih.grad.abs().sum()),0)
        self.assertGreater(float(self.model.affinity[-1].weight.grad.abs().sum()),0)

    def test_unreliable_query_is_not_a_positive_new_object(self):
        logits=torch.randn(1,1,4,requires_grad=True);birth=torch.zeros(1,1,requires_grad=True)
        old=self.model.empty_objects('cpu')
        out=dict(previous_objects=old,matching=dict(logits=logits,birth_logits=birth,
                 candidate_to_persistent=torch.tensor([-1]),kind=torch.tensor([3]),reliable=torch.tensor([False]),overflow=0),
                 full=dict(active_mask=old.active_mask))
        loss,metrics=matching_loss(out,{0:42},{},set(),torch.tensor([42]))
        self.assertEqual(metrics['matching_total'],0)
        self.assertEqual(metrics['birth_gt'],1) # genuine GT new object was missed
        self.assertEqual(metrics['birth_tp'],0)
        loss.backward();self.assertGreater(float(birth.grad),0) # negative, not positive birth target


if __name__=='__main__':unittest.main()
