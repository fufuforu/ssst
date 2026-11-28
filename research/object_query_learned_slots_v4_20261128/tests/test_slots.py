import unittest
from unittest.mock import patch
import torch
from b2.config import Config
from b2.objects import Understanding
from b2.supervision import TrackletCriterion,aggregate_object_metrics
from b2.memory_losses import understanding_loss
from test_model import fixture


def sequence():
    torch.manual_seed(42);m=fixture()
    x=torch.rand(1,4,3,8,8);k=torch.tensor([8.,8.,4.,4.]).repeat(1,4,1)
    return m,x,k


def run_criterion():
    m,x,k=sequence();outputs,state=m(x,k)
    sem=torch.full((7,8,8),2,dtype=torch.long);ins=torch.full((7,8,8),7,dtype=torch.long)
    gt=dict(semantic=sem,instance=ins,rgb=torch.rand(7,3,8,8),depth_m=torch.ones(7,1,8,8),
        c2w=torch.eye(4).repeat(7,1,1),intrinsics=k[0,0].repeat(7,1),novel_eligible=torch.ones(3,dtype=torch.bool))
    return m,outputs,state,gt


class FixedSlots(unittest.TestCase):
    def test_learned_initial_queries_and_constant_identity(self):
        m,x,k=sequence();outputs,state=m(x,k)
        self.assertEqual(tuple(m.understanding.initial.shape),(1,3,16))
        for o in outputs:
            self.assertEqual(tuple(o['full']['object_ids'].shape),(1,3))
            self.assertTrue(torch.equal(o['full']['object_ids'],torch.arange(3)[None]))
            self.assertTrue(bool(o['full']['active_mask'].all()))
        self.assertFalse(any(n.startswith(('proposal.','affinity.','birth.','child_mlp.')) for n,_ in m.understanding.named_parameters()))

    def test_token_probability_normalization_and_identical_children(self):
        m,x,k=sequence();outputs,_=m(x,k)
        for o in outputs:
            for p in [o['full'],o['solo']]:
                a=p['token_membership'];torch.testing.assert_close(a.sum(-1),torch.ones_like(a[...,0]))
                gs=p['membership'].reshape(1,a.shape[1],16,5)
                torch.testing.assert_close(gs,a[:,:,None].expand(-1,-1,16,-1),rtol=0,atol=0)

    def test_last_frame_reaches_initial_and_first_updated_query(self):
        m,x,k=sequence();outputs,_=m(x,k)
        first=outputs[0]['slot_objects'].object_queries;first.retain_grad()
        outputs[-1]['full']['class_logits'].square().sum().backward()
        self.assertGreater(float(first.grad.abs().sum()),0)
        self.assertGreater(float(m.understanding.initial.grad.abs().sum()),0)

    def test_unoccupied_slots_can_update_outside_frustum(self):
        m,x,k=sequence();u=m.understanding
        outputs,state=m(x[:,:1],k[:,:1]);old=state.objects.detach();old.object_confidence.zero_();old.centers[...,2]=-1
        with torch.no_grad():u.visible.bias.fill_(-100)
        new,p=u.propagate(old,outputs[0]['candidate_spatial'],state.semantic,None,None,torch.eye(4)[None],k[:,0])
        torch.testing.assert_close(p['visibility_gate'],torch.ones_like(p['visibility_gate']))
        self.assertFalse(torch.equal(new.object_queries,old.object_queries))

    def test_occupied_invisible_slots_keep_query_and_geometry(self):
        m,x,k=sequence();outputs,state=m(x[:,:1],k[:,:1]);u=m.understanding
        old=state.objects.detach();old.object_confidence.fill_(1);old.centers[...,2]=-1
        new,p=u.propagate(old,outputs[0]['candidate_spatial'],state.semantic,None,None,torch.eye(4)[None],k[:,0])
        torch.testing.assert_close(new.object_queries,old.object_queries,rtol=0,atol=0)
        assoc=u.associate(new,state.semantic,outputs[0]['solo']['gaussians'],None,outputs[0]['candidate_spatial'])
        geo=u.update_geometry(new,assoc,outputs[0]['candidate_spatial'],outputs[0]['candidate_mass'],p)
        torch.testing.assert_close(geo.centers,old.centers,rtol=0,atol=0)

    def test_tala_matches_only_free_queries_to_new_gt(self):
        import b2.memory_losses as ml
        m,out,state,gt=run_criterion();criterion=TrackletCriterion(m.c)
        def render(o,t):return m.render(o['solo'],gt['c2w'][t:t+1][None],gt['intrinsics'][t:t+1][None])
        _,_,assigned,bindings,_=criterion.step(out[0],render(out[0],0),gt,0)
        self.assertEqual(len(assigned),1);fixed=dict(bindings)
        gt['instance'][1,:,4:]=8;gt['semantic'][1,:,4:]=3
        solver=ml.linear_sum_assignment;shapes=[]
        def inspect(cost):shapes.append(cost.shape);return solver(cost)
        with patch('b2.memory_losses.linear_sum_assignment',side_effect=inspect):
            _,_,assigned,bindings,_=criterion.step(out[1],render(out[1],1),gt,1)
        self.assertEqual(shapes,[(2,1)]);self.assertEqual(set(assigned.values()),{8})
        for q,iid in fixed.items():self.assertEqual(bindings[q],iid)
        gt['instance'][2].fill_(8);gt['semantic'][2].fill_(3)
        with patch('b2.memory_losses.linear_sum_assignment',side_effect=AssertionError('No newborn')):
            _,_,assigned,later,categories=criterion.step(out[2],render(out[2],2),gt,2)
        self.assertEqual(assigned,{});self.assertEqual(later,bindings)
        self.assertIn(7,later.values());self.assertEqual(len(categories),2)

    def test_gt_ledger_does_not_mutate_queries_or_occupancy(self):
        m,out,state,gt=run_criterion();before=out[0]['slot_objects'].clone()
        p=out[0]['propagation']['occupied'].clone()
        render=m.render(out[0]['solo'],gt['c2w'][:1][None],gt['intrinsics'][:1][None])
        TrackletCriterion(m.c).step(out[0],render,gt,0)
        torch.testing.assert_close(out[0]['slot_objects'].object_queries,before.object_queries)
        torch.testing.assert_close(out[0]['propagation']['occupied'],p)

    def test_full_production_sequence_objective_backward(self):
        from b2.losses import sequence_loss
        m,out,state,gt=run_criterion()
        def rgb(render,truth,indices,perceptual,c,weight):
            return (render['images_pred']-truth['rgb'][indices][None]).abs().mean(),dict(psnr=1.,ssim=.1,lpips=.1,depth_absrel=.1,depth_rmse=.1)
        with patch('b2.losses.rgb_terms',side_effect=rgb):loss,metrics=sequence_loss(m,out,dict(supervision=gt),None,101,4060)
        self.assertTrue(bool(torch.isfinite(loss)));loss.backward()
        for value in [m.understanding.initial,m.understanding.anchor_projection[-1].weight,m.understanding.token_key[-1].weight]:
            self.assertIsNotNone(value.grad);self.assertGreater(float(value.grad.abs().sum()),0)
        self.assertIn('object/step4/free_query_count',metrics)

    def test_autocast_fixed_slots_and_probability_backprop(self):
        m,x,k=sequence()
        with torch.autocast('cpu',dtype=torch.bfloat16):out,_=m(x[:,:2],k[:,:2])
        loss=out[-1]['full']['token_membership'][...,0].mean()+out[-1]['full']['class_logits'].square().mean()
        loss.backward();self.assertTrue(bool(torch.isfinite(m.understanding.initial.grad).all()))

    def test_geometry_gradient_isolation_is_explicit_and_switchable(self):
        m,x,k=sequence();out,state=m(x[:,:1],k[:,:1]);u=m.understanding
        spatial=out[0]['candidate_spatial'].detach();spatial.latent_tokens.requires_grad_()
        semantic=state.semantic.detach();semantic.semantic_tokens.requires_grad_()
        u.token_features(semantic,spatial).square().sum().backward()
        self.assertIsNone(spatial.latent_tokens.grad)
        self.assertGreater(float(semantic.semantic_tokens.grad.abs().sum()),0)
        u.cfg.detach_anchor_for_understanding=False
        u.token_features(semantic,spatial).square().sum().backward()
        self.assertGreater(float(spatial.latent_tokens.grad.abs().sum()),0)

    def test_production_entrypoints_import(self):
        import b2.preflight,b2.train,b2.evaluate,b2.infer
        self.assertEqual(b2.preflight.VERSION,'object_query_learned_slots_v4')

    def test_inference_does_not_call_hungarian(self):
        m,x,k=sequence()
        with torch.no_grad(),patch('scipy.optimize.linear_sum_assignment',side_effect=AssertionError('Inference matcher')):
            out,state=m(x,k)
        self.assertEqual(state.objects.object_queries.shape[1],3)

if __name__=='__main__':unittest.main()
