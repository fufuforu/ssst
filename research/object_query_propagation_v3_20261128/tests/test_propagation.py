import unittest
from unittest.mock import patch
import torch
from b2.objects import Understanding
from b2.config import Config
from b2.supervision import TrackletCriterion
from streaming_v1.state import ObjectState
from test_model import fixture


def setup(n=3):
    c=Config(max_objects=n,semantic_dim=16,decoder_dim=16,identity_dim=4,heads=2,image_size=8,
             object_decoder_blocks=2,checkpoint_blocks=False,min_mask_pixels=1,bootstrap_min_pixels=1)
    module=Understanding(c)
    old=module.empty_objects('cpu')
    old.active_mask[0,0]=True;old.object_ids[0,0]=0
    old.object_queries[0,0]=torch.randn(16);old.centers[0,0]=torch.tensor([0.,0.,1.])
    q=torch.randn(1,2,16,requires_grad=True)
    proposal=ObjectState(q,torch.arange(2)[None],q[:,:,:4],q.new_ones(1,2),
        torch.ones(1,2,dtype=torch.bool),q.new_tensor([[[0.,0.,1.],[.1,0.,1.]]]),q.new_ones(1,2,3)*.1)
    return c,module,old,proposal


def run(module,old,proposal):
    return module.propagate(old,proposal,torch.randn(1,16,2,2),[torch.randn(1,4,16)],
        torch.eye(4)[None],torch.tensor([[8.,8.,4.,4.]]))


def truth():
    sem=torch.full((2,4,4),2,dtype=torch.long);ins=torch.full((2,4,4),7,dtype=torch.long)
    return dict(semantic=sem,instance=ins)


def criterion_case(admit=True):
    c,m,old,proposal=setup();old=m.empty_objects('cpu')
    with torch.no_grad():
        m.birth.weight.zero_();m.birth.bias.fill_(10 if admit else -10)
        m.detection.weight.zero_();m.detection.bias.fill_(10)
    objects,proposals,p=run(m,old,proposal)
    classes=torch.randn(1,2,19,requires_grad=True)
    prediction=dict(class_logits=classes,p_class=classes.softmax(-1),active_mask=proposals.active_mask,
        mask_indices=[0,1])
    masks=torch.sigmoid(torch.randn(1,1,4,4,4,requires_grad=True))
    render=dict(region_mass=masks,semantic_scores=torch.softmax(torch.randn(1,1,20,4,4),2))
    out=dict(propagation=p,solo=prediction,previous_objects=old,
        source_masks=[torch.ones(4,4,dtype=torch.bool)]*2,
        full=dict(active_mask=objects.active_mask,object_ids=objects.object_ids))
    return c,m,out,render,proposals


class Propagation(unittest.TestCase):
    def test_no_legacy_parameters(self):
        _,m,_,_=setup()
        names=list(dict(m.named_parameters()))
        self.assertFalse(any(n.startswith(('affinity.','fusion.','object_update.')) for n in names))

    def test_inference_does_not_call_solver(self):
        _,m,old,proposal=setup()
        with patch('scipy.optimize.linear_sum_assignment',side_effect=AssertionError('solver in inference')):
            new,_,_=run(m,old,proposal)
        self.assertEqual(int(new.object_ids[0,0]),0)

    def test_out_of_view_retained_bitwise(self):
        _,m,old,proposal=setup();old.centers[0,0,2]=-1
        new,_,p=run(m,old,proposal)
        torch.testing.assert_close(new.object_queries[:,0],old.object_queries[:,0],rtol=0,atol=0)
        self.assertTrue(bool(new.active_mask[0,0]));self.assertEqual(float(p['visibility_gate'][0,0]),0.)

    def test_gate_differentiable_and_cross_query_gradient(self):
        _,m,old,proposal=setup();old.object_queries.requires_grad_()
        new,_,p=run(m,old,proposal)
        new.object_queries[:,0].square().sum().backward()
        self.assertGreater(float(m.visible.weight.grad.abs().sum()),0)
        self.assertGreater(float(proposal.object_queries.grad.abs().sum()),0)
        self.assertGreater(float(old.object_queries.grad.abs().sum()),0)

    def test_all_slots_full_history_not_replaced(self):
        _,m,old,proposal=setup(1)
        with torch.no_grad():m.birth.bias.fill_(100);m.detection.bias.fill_(100)
        new,_,p=run(m,old,proposal)
        self.assertEqual(len(p['admitted_slots']),0);self.assertEqual(p['overflow'],2)
        self.assertTrue(torch.equal(new.object_ids,old.object_ids))

    def test_bfloat16_autocast_birth_into_float_memory(self):
        _,m,old,proposal=setup()
        proposal.object_confidence=proposal.object_confidence.bfloat16()
        with torch.no_grad():
            m.birth.weight.zero_();m.birth.bias.fill_(10)
            m.detection.weight.zero_();m.detection.bias.fill_(10)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            new,_,p=run(m,old,proposal)
        self.assertEqual(len(p['admitted_slots']),2)
        self.assertEqual(new.object_confidence.dtype,torch.float32)
        self.assertEqual(new.object_queries.dtype,torch.float32)
        new.object_queries.square().sum().backward()
        self.assertGreater(float(proposal.object_queries.grad.abs().sum()),0)

    def test_empty_proposals_and_empty_memory(self):
        _,m,old,proposal=setup();old=m.empty_objects('cpu')
        proposal=proposal.map(lambda x:x[:,:0])
        new,_,p=run(m,old,proposal)
        self.assertEqual(int(new.active_mask.sum()),0);self.assertEqual(p['birth_logits'].numel(),0)

    def test_rejected_positive_birth_gradient_and_rediscovery(self):
        c,m,out,render,_=criterion_case(False);criterion=TrackletCriterion(c)
        out['propagation']['birth_logits'].retain_grad()
        loss,metrics,assignment,bindings,_=criterion.step(out,render,truth(),0)
        self.assertEqual(len(assignment),1);self.assertEqual(bindings,{})
        self.assertEqual(metrics['rejected_positive_count'],1)
        loss.backward()
        self.assertGreater(float(out['propagation']['birth_logits'].grad.abs().sum()),0)
        _,metrics,next_assignment,bindings,_=criterion.step(out,render,truth(),1)
        self.assertEqual(len(next_assignment),1);self.assertEqual(metrics['rediscoverable_gt'],1)

    def test_inherited_assignment_never_rematched(self):
        c,m,out,render,_=criterion_case(True);criterion=TrackletCriterion(c)
        _,_,assignment,bindings,_=criterion.step(out,render,truth(),0)
        self.assertEqual(len(bindings),1)
        out['previous_objects'].active_mask=out['full']['active_mask'].clone()
        # Bookkeeping does not change model routing or its state.
        slots=out['previous_objects'].active_mask[0].nonzero().flatten()
        out['previous_objects'].object_ids=out['full']['object_ids'].clone()
        out['propagation']['history_slots']=slots
        out['propagation']['visibility_logits']=torch.zeros(1,len(slots),requires_grad=True)
        out['propagation']['visibility_gate']=torch.ones(1,len(slots))*.5
        out['propagation']['history_update_norm']=torch.ones(1,len(slots))
        out['propagation']['admitted_slots']=torch.empty(0,dtype=torch.long)
        out['propagation']['admitted_proposals']=torch.empty(0,dtype=torch.long)
        with patch('b2.memory_losses.linear_sum_assignment',side_effect=AssertionError('no newborn')):
            _,_,new_assignment,newbindings,_=criterion.step(out,render,truth(),1)
        self.assertEqual(new_assignment,{});self.assertEqual(bindings,newbindings)

    def test_gt_does_not_mutate_routing(self):
        c,m,out,render,_=criterion_case(True);before={k:v.clone() for k,v in out['propagation'].items() if torch.is_tensor(v)}
        TrackletCriterion(c).step(out,render,truth(),0)
        for k,v in before.items():torch.testing.assert_close(out['propagation'][k],v)

    def test_rejected_queries_get_understanding_gradient(self):
        from b2.memory_losses import understanding_loss
        c,m,out,render,_=criterion_case(False)
        _,_,mapping,_,_=TrackletCriterion(c).step(out,render,truth(),0)
        loss,_,_=understanding_loss(out['solo'],render,truth(),[0],torch.tensor([7]),proposal_map=mapping,baseline=True)
        loss.backward();self.assertGreater(float(out['solo']['class_logits'].grad.abs().sum()),0)

    def test_four_frame_query_bptt_and_independent_spatial_rejection(self):
        torch.manual_seed(14);model=fixture()
        with torch.no_grad():
            model.understanding.birth.weight.zero_();model.understanding.birth.bias.fill_(10)
            model.understanding.detection.weight.zero_();model.understanding.detection.bias.fill_(10)
        original=model.admission
        def reject_spatial(*args,**kwargs):
            keep,stats=original(*args,**kwargs)
            return (keep if args[1] is None else torch.zeros_like(keep)),stats
        model.admission=reject_spatial
        outputs,state=model(torch.rand(1,4,3,8,8),torch.tensor([8.,8.,4.,4.]).repeat(1,4,1))
        self.assertEqual(len(outputs),4);self.assertEqual(outputs[-1]['num_tokens'],4)
        self.assertGreater(int(state.objects.active_mask.sum()),0)
        first=outputs[0]['candidate_objects'].object_queries
        first.retain_grad()
        outputs[-1]['full']['membership'].sum().backward()
        self.assertIsNotNone(first.grad);self.assertGreater(float(first.grad.abs().sum()),0)

if __name__=='__main__':unittest.main()
