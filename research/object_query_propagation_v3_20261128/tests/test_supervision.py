import unittest
from unittest.mock import patch
import torch
from b2.memory_losses import understanding_loss
from b2.training import aggregate_scalars
from b2.supervision import TrackletCriterion
from test_propagation import criterion_case,truth


class Assignment(unittest.TestCase):
    def test_production_entrypoints_import(self):
        import b2.preflight,b2.evaluate,b2.train,b2.infer
        self.assertEqual(b2.preflight.VERSION,'object_query_propagation_v3')

    def test_invisible_history_preserves_category_gradient(self):
        logits=torch.zeros(1,1,19,requires_grad=True)
        pred=dict(class_logits=logits,p_class=logits.softmax(-1),active_mask=torch.ones(1,1,dtype=torch.bool))
        render=dict(region_mass=torch.full((1,1,3,4,4),.2,requires_grad=True),
                    semantic_scores=torch.full((1,1,20,4,4),.05))
        gt=dict(semantic=torch.zeros(1,4,4,dtype=torch.long),instance=torch.zeros(1,4,4,dtype=torch.long))
        with patch('b2.memory_losses.linear_sum_assignment',side_effect=AssertionError('fixed mapping must not rematch')):
            loss,mapping,_=understanding_loss(pred,render,gt,[0],torch.tensor([7]),proposal_map={0:7},known_labels={0:4},baseline=True)
        loss.backward()
        self.assertLess(float(logits.grad[0,0,4]),0)
        self.assertGreater(float(logits.grad[0,0,18]),0)
        self.assertEqual(mapping,{}) # no visible mask, but class target remains.

    def test_discovery_ratios_pool_counts(self):
        rows={'object/step1/discovery_tp':[1.], 'object/step1/discovery_pred':[2.],
              'object/step1/discovery_gt':[1.], 'object/step2/discovery_tp':[2.],
              'object/step2/discovery_pred':[8.], 'object/step2/discovery_gt':[4.]}
        result=aggregate_scalars(rows,'cpu',1)
        self.assertAlmostEqual(result['object/discovery_precision'],.3)
        self.assertAlmostEqual(result['object/discovery_recall'],.6)

    def test_full_loss_supervision_uses_no_global_rematching(self):
        import inspect,b2.losses
        source=inspect.getsource(b2.losses.sequence_loss)
        self.assertIn('history_map,known_labels=known_labels',source)
        self.assertNotIn('matching_loss(',source)
        self.assertNotIn('bootstrap',source.replace('bootstrap_total=None',''))

    def test_duplicate_birth_count_not_hidden_by_bipartite_assignment(self):
        c,m,out,render,_=criterion_case(True)
        _,metrics,assignment,bindings,_=TrackletCriterion(c).step(out,render,truth(),0)
        self.assertEqual(len(assignment),1)
        self.assertEqual(metrics['birth_pred'],2)
        self.assertEqual(metrics['duplicate_births'],1)
        self.assertEqual(len(bindings),1)

    def test_missing_gt_can_be_discovered_later_not_seen_once_excluded(self):
        c,m,out,render,_=criterion_case(False);criterion=TrackletCriterion(c)
        criterion.seen.add(7)
        _,metrics,assignment,bindings,_=criterion.step(out,render,truth(),0)
        self.assertEqual(metrics['discovery_gt'],1)
        self.assertEqual(len(assignment),1)
        self.assertEqual(bindings,{})

if __name__=='__main__':unittest.main()

class FullSequenceObjective(unittest.TestCase):
    def test_four_frame_production_objective_backward(self):
        from test_model import fixture
        from b2.losses import sequence_loss
        model=fixture()
        with torch.no_grad():
            model.understanding.birth.weight.zero_();model.understanding.birth.bias.fill_(10)
            model.understanding.detection.weight.zero_();model.understanding.detection.bias.fill_(10)
        images=torch.rand(1,4,3,8,8);k=torch.tensor([8.,8.,4.,4.]).repeat(1,4,1)
        outputs,_=model(images,k)
        gt=dict(rgb=torch.rand(7,3,8,8),semantic=torch.full((7,8,8),2,dtype=torch.long),
            instance=torch.ones(7,8,8,dtype=torch.long),depth_m=torch.ones(7,1,8,8),
            c2w=torch.eye(4).repeat(7,1,1),intrinsics=k[0,0].repeat(7,1),novel_eligible=torch.ones(3,dtype=torch.bool))
        def rgb(render,truth,indices,perceptual,c,weight):
            value=(render['images_pred']-truth['rgb'][indices][None]).abs().mean()
            return value,dict(psnr=1.,ssim=.1,lpips=.1,depth_absrel=.1,depth_rmse=.1)
        with patch('b2.losses.rgb_terms',side_effect=rgb):
            loss,metrics=sequence_loss(model,outputs,dict(supervision=gt),None,101,4060)
        self.assertTrue(bool(torch.isfinite(loss)));loss.backward()
        self.assertGreater(float(model.understanding.object_decoder[0].linear1.weight.grad.abs().sum()),0)
        self.assertIn('object/step4/discovery_recall',metrics)
        self.assertIn('loss/object_propagation',metrics)

class ObjectMetricAggregation(unittest.TestCase):
    def test_identity_ratio_empty_frame_and_weighted_update(self):
        from b2.supervision import aggregate_object_metrics
        rows=[dict(inherited_id_consistent=0,inherited_id_checks=0,inherited_query_count=0,
                   history_update_norm=0.,visibility_gate_mean=0.,history_update_max=0.,active_query_count=0),
              dict(inherited_id_consistent=2,inherited_id_checks=2,inherited_query_count=2,
                   history_update_norm=3.,visibility_gate_mean=.5,history_update_max=4.,active_query_count=2),
              dict(inherited_id_consistent=6,inherited_id_checks=6,inherited_query_count=6,
                   history_update_norm=1.,visibility_gate_mean=.25,history_update_max=2.,active_query_count=6,_final_frame=True)]
        result=aggregate_object_metrics(rows)
        self.assertEqual(result['slot_identity_consistency'],1.)
        self.assertEqual(result['history_update_norm'],1.5)
        self.assertEqual(result['visibility_gate_mean'],.3125)
        self.assertEqual(result['history_update_max'],4.)
        self.assertEqual(result['active_query_count'],6.)

    def test_no_history_is_not_an_identity_success(self):
        c,m,out,render,_=criterion_case(False)
        _,metrics,_,_,_=TrackletCriterion(c).step(out,render,truth(),0)
        self.assertEqual(metrics['inherited_id_consistent'],0)
        self.assertEqual(metrics['inherited_id_checks'],0)
