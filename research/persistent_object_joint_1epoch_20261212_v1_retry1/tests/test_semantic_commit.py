import unittest
from types import SimpleNamespace
import torch
from streamid.persistent_supervision import SupervisionLedger,supervised_frame

class SemanticCommitTests(unittest.TestCase):
    def fixture(self,history):
        sem=torch.full((2,2),2,dtype=torch.long);ins=torch.ones((2,2),dtype=torch.long)
        nh=int(history);q=nh+3;obs=nh
        cls=torch.full((q,21),-5.);cls[:,2]=5;cls.requires_grad_()
        masks=torch.zeros(q,2,2);masks[:nh+1]=.9;masks.requires_grad_()
        support=dict(supervision_mode='P1b',source_indices=torch.arange(4),source_superpoint_ids=torch.zeros(4,dtype=torch.long),num_superpoints=1,
            stuff_indices=(nh+1,nh+2),query_indices=torch.tensor([obs]),observation_indices=(obs,),persistent_ids=(7,) if history else (),
            observed_states=torch.ones(nh,dtype=torch.bool),association_confidence=torch.ones(q),committed_query_ids={})
        ledger=SupervisionLedger()
        if history:ledger.bindings[7]=1
        row=supervised_frame(cls,masks,sem,ins,SimpleNamespace(support_purity=.5),torch.ones(q,dtype=torch.bool),support,ledger)
        return obs,cls,masks,row

    def test_history_coverage_never_flips_current_semantic_target(self):
        for history in (False,True):
            obs,cls,masks,row=self.fixture(history)
            self.assertEqual(int(row['labels'][obs]),2)
            row['classification'].backward(retain_graph=True)
            self.assertGreater(float(cls.grad[obs,20]),0.)
            g=torch.autograd.grad(row['thing_bce'],masks)[0]
            self.assertLess(float(g[obs].mean()),0.)
            self.assertEqual(int(row['matched_ids'][obs]),0 if history else 1)
            self.assertEqual(int((row['matched_ids']>0).sum()),1)

    def test_same_GT_discoveries_keep_semantics_with_unique_identity_target(self):
        sem=torch.full((2,2),2,dtype=torch.long);ins=torch.ones((2,2),dtype=torch.long)
        cls=torch.randn(4,21);masks=torch.full((4,2,2),.8)
        support=dict(supervision_mode='P1b',source_indices=torch.arange(4),source_superpoint_ids=torch.tensor([0,0,1,1]),num_superpoints=2,
            stuff_indices=(2,3),query_indices=torch.tensor([0,1]),observation_indices=(0,1),persistent_ids=(),observed_states=torch.empty(0,dtype=torch.bool),association_confidence=torch.ones(4))
        row=supervised_frame(cls,masks,sem,ins,SimpleNamespace(support_purity=.5),torch.ones(4,dtype=torch.bool),support,SupervisionLedger())
        self.assertEqual(row['labels'][:2].tolist(),[2,2])
        self.assertEqual(int((row['matched_ids']>0).sum()),1)
        self.assertEqual(len(row['positive_queries']),1)
        self.assertEqual(len(row['semantic_positive_queries']),2)
        self.assertEqual(row['rows'].numel(),3)  # one unique Thing plus two Stuff

    def test_unsupported_current_query_still_has_NoObject_target(self):
        obs,cls,masks,row=self.fixture(False)
        # Directly construct a support-only background region.
        sem=torch.zeros(2,2,dtype=torch.long);ins=torch.zeros(2,2,dtype=torch.long)
        support=dict(supervision_mode='P1b',source_indices=torch.arange(4),source_superpoint_ids=torch.zeros(4,dtype=torch.long),num_superpoints=1,
            stuff_indices=(1,2),query_indices=torch.tensor([0]),observation_indices=(0,),persistent_ids=(),observed_states=torch.empty(0,dtype=torch.bool),association_confidence=torch.ones(3))
        row=supervised_frame(cls,masks,sem,ins,SimpleNamespace(support_purity=.5),torch.ones(3,dtype=torch.bool),support,SupervisionLedger())
        self.assertEqual(int(row['labels'][0]),20)
        self.assertEqual(len(row['semantic_positive_queries']),0)

if __name__=='__main__':unittest.main()
