import unittest
import torch
import test_persistent_state as fixtures
from streamid.persistent_state import PersistentStateUpdater
from streamid.persistent_supervision import supervised_frame

class RepairTests(unittest.TestCase):
    def test_observations_frozen_and_separate_from_persistent_readouts(self):
        for variant in ('P1a','P1b','P2a','P2b'):
            c,obj,geom,head=fixtures.Tests().decoder_fixture();obj.requires_grad_(False)
            updater=PersistentStateUpdater(16,variant)
            out=obj(geom,torch.arange(4)[None,None],[{}],updater,head,None)
            s=out['query_support'][0]
            self.assertFalse(s['observation_tokens'].requires_grad)
            self.assertTrue(out['object_tokens'].requires_grad)
            self.assertNotEqual(s['observation_tokens'].data_ptr(),out['object_tokens'].data_ptr())
            raw=s['observation_tokens'].clone()
            out['class_logits'].square().mean().backward()
            with torch.no_grad():
                for p in updater.parameters():
                    if p.grad is not None:p.add_(p.grad,alpha=-1e-3)
            again=obj(geom,torch.arange(4)[None,None],[{}],updater,head,None)
            torch.testing.assert_close(raw,again['query_support'][0]['observation_tokens'],rtol=0,atol=0)

    def test_b_associated_observation_stays_eligible_for_recovery(self):
        c,obj,geom,head=fixtures.Tests().decoder_fixture();obj.requires_grad_(False)
        # All observations are valid Things with nonempty membership; the fake
        # ID head associates them to the existing history. No GT in the forward.
        with torch.no_grad():
            obj.classifier.weight.zero_();obj.classifier.bias.fill_(-8);obj.classifier.bias[2]=8
            for layer in (obj.anchor_projection,obj.object_projection):
                layer.weight.zero_();layer.bias.fill_(1)
        updater=PersistentStateUpdater(16,'P1b')
        updater.memory.commit(1,torch.randn(16),torch.zeros(3),torch.ones(21)/21,.9,0,True)
        out=obj(geom,torch.arange(4)[None,None],[{}],updater,fixtures.FixedID(),None)
        s=out['query_support'][0];obs=list(s['observation_indices'])
        self.assertTrue(s['observed_states'][0])
        self.assertTrue(out['query_valid'][0,0,obs].any())
        self.assertTrue((s['proposed_ids'][obs]==1).all())

    def test_recovery_does_not_make_existing_identity_no_object(self):
        c,sem,ins,sup,cls,masks,ledger=fixtures.Tests().fixture()
        masks[0]=.01;cls.requires_grad_()
        row=supervised_frame(cls,masks,sem,ins,c,torch.ones(5,dtype=torch.bool),sup,ledger)
        self.assertEqual(int(row['matched_ids'][1]),11)
        self.assertTrue(row['ignored_history'][0])
        row['classification'].backward()
        self.assertEqual(float(cls.grad[0].abs().sum()),0.)

    def test_production_ID_loss_credits_actual_emitted_state(self):
        from types import SimpleNamespace
        from streamid.sequential_front import merge_frame_results
        from streamid.losses import understanding_loss
        c,obj,geom,head=fixtures.Tests().decoder_fixture();obj.requires_grad_(False)
        with torch.no_grad():head.new_gate[-1].weight.fill_(.1)
        obj.persistent_state=PersistentStateUpdater(16,'P1b');frames=[]
        for t in range(2):
            out=obj(geom,torch.arange(4)[None,None],[{}],obj.persistent_state,head,None)
            out['tokens']=torch.zeros(1,1,4,16);out['gaussians']=torch.zeros(1,1,8,14)
            out['query_support'][0]['committed_query_ids']={0:1}
            if t==0:obj.persistent_state.memory.commit(1,out['object_tokens'][0,0,0],torch.zeros(3),out['class_logits'][0,0,0].softmax(-1),.9,0,True)
            frames.append(out)
        class MaskRenderer:
            def __call__(self,gs,features,c2w,k,**kwargs):
                b,n,q=features.shape
                return dict(masks=features.mean(1).reshape(b,1,q,1,1).expand(b,1,q,2,2))
        truth=dict(c2w=torch.eye(4).repeat(2,1,1),k=torch.eye(3).repeat(2,1,1),semantic=torch.tensor([[[2,2],[3,3]]]*2),instance=torch.tensor([[[11,11],[22,22]]]*2))
        terms,_=understanding_loss(SimpleNamespace(c=c,identity=head),merge_frame_results(frames),truth,MaskRenderer())
        grads=torch.autograd.grad(terms['production_id_prediction'],tuple(obj.persistent_state.parameters()),allow_unused=True)
        self.assertGreater(sum(float(g.abs().sum()) for g in grads if g is not None),0.)

    def test_visible_but_unobserved_history_is_not_forced_to_fit_current_mask(self):
        c,sem,ins,sup,cls,masks,ledger=fixtures.Tests().fixture()
        sup['observed_states'][0]=False;cls.requires_grad_()
        row=supervised_frame(cls,masks,sem,ins,c,torch.tensor([False,True,True,True,True]),sup,ledger)
        self.assertTrue(row['ignored_history'][0]);self.assertEqual(int(row['matched_ids'][0]),0)
        self.assertEqual(int(row['matched_ids'][1]),11)
        row['classification'].backward();self.assertEqual(float(cls.grad[0].abs().sum()),0.)

if __name__=='__main__':unittest.main()
