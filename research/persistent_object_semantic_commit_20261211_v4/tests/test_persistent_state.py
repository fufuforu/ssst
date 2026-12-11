import unittest
from types import SimpleNamespace
import torch
from torch import nn
from streamid.config import Config
from streamid.persistent_state import PersistentObjectMemory,PersistentStateUpdater,one_to_one_state_matches,observation_routes
from streamid.persistent_supervision import SupervisionLedger,supervised_frame
from streamid.objects import Objects
from streamid.objects_p0 import Objects as P0Objects
from streamid.explicit_identity import ExplicitIdentity
from streamid.losses import understanding_loss
from streamid.sequential_front import merge_frame_results

torch.set_num_threads(2)

class FixedID:
    threshold=.5
    def associate(self,features,history,words):
        n=len(features);s=len(words)
        return dict(p_new=torch.zeros(n),old_prob=torch.ones(n,s)/max(s,1),words=words,log_probs=torch.zeros(n,9))

class Tests(unittest.TestCase):
    def test_shared_seed_enables_deterministic_runtime(self):
        import os,random,numpy as np
        from common import seed
        seed();a=(torch.rand(4),np.random.rand(4),random.random())
        seed();b=(torch.rand(4),np.random.rand(4),random.random())
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertIn(os.environ['CUBLAS_WORKSPACE_CONFIG'],(':4096:8',':16:8'))
        self.assertTrue(torch.equal(a[0],b[0]));self.assertTrue(np.array_equal(a[1],b[1]));self.assertEqual(a[2],b[2])
    def test_masked_greedy_and_shapes(self):
        scores=torch.tensor([[100.,.8],[.7,.6]])
        allowed=torch.tensor([[False,True],[True,True]])
        self.assertEqual(one_to_one_state_matches(scores,allowed),{0:1,1:0})
        with self.assertRaises(ValueError):one_to_one_state_matches(scores,torch.ones(2,1))
        self.assertEqual(one_to_one_state_matches(torch.empty(0,3),torch.empty(0,3,dtype=torch.bool)),{})
    def test_memory_preserves_hidden_and_rejects_duplicate_commit(self):
        m=PersistentObjectMemory();q=torch.randn(16);c=torch.zeros(3);p=torch.ones(21)/21
        m.commit(1,q,c,p,.8,0,True);m.commit(1,q+1,c,p,.8,1,False)
        self.assertTrue(torch.equal(m.states[1].query,q));self.assertEqual(m.states[1].last_seen,0)
        with self.assertRaises(ValueError):m.commit(1,q,c,p,.8,0,True)
        m.clear();self.assertFalse(m.states)
    def test_wrong_ID_contenders_not_blindly_averaged(self):
        mask=torch.tensor([[1.,1.,0.],[0.,0.,1.]])
        r=observation_routes(FixedID(),torch.randn(3,4),torch.randn(1,4),torch.tensor([7]),torch.tensor([2,2,2]),mask,torch.ones(3,dtype=torch.bool))
        self.assertEqual(r['groups'][0],[0,1]);self.assertEqual(r['proposal'].tolist(),[0,0,-1])
    def test_same_architecture_pair_and_zero_evidence(self):
        torch.manual_seed(1);a=PersistentStateUpdater(16,'P1a')
        torch.manual_seed(1);b=PersistentStateUpdater(16,'P2a')
        self.assertEqual(set(a.state_dict()),set(b.state_dict()))
        for k,v in a.state_dict().items():self.assertTrue(torch.equal(v,b.state_dict()[k]))
        prev=torch.randn(2,16);dec=torch.randn(2,16)
        self.assertTrue(torch.equal(prev,a(prev,dec,dec,torch.zeros(2),torch.zeros(2))))
        a(prev,dec,dec,torch.ones(2),torch.zeros(2)).square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in a.parameters()))
    def fixture(self,variant='P1a',historical_raw=11,visible=True):
        c=Config();sem=torch.tensor([[2,2],[3,3]]);ins=torch.tensor([[11,11],[22,22]])
        if not visible:sem[:1]=0;ins[:1]=0
        support=dict(supervision_mode=variant,num_superpoints=2,stuff_indices=(3,4),source_indices=torch.arange(4),source_superpoint_ids=torch.tensor([0,0,1,1]),query_indices=torch.tensor([1,2]),persistent_ids=(7,),observed_states=torch.tensor([True]),association_confidence=torch.ones(5),observation_indices=(1,2),committed_query_ids={})
        classes=torch.full((5,21),-5.);classes[0,2]=5;classes[1,3]=5;classes[2,3]=5
        masks=torch.full((5,2,2),.05);masks[0,0]=.95;masks[1,0]=.95;masks[2,1]=.95
        ledger=SupervisionLedger();ledger.bindings[7]=historical_raw
        return c,sem,ins,support,classes,masks,ledger
    def test_identity_binding_does_not_follow_wrong_current_match(self):
        c,sem,ins,sup,cls,masks,ledger=self.fixture()
        # Superpoint1 observes raw22. A predicted association to state7 must
        # never redirect state7's target from11 to22.
        sup['state_matches']=((1,0),)
        row=supervised_frame(cls,masks,sem,ins,c,torch.ones(5,dtype=torch.bool),sup,ledger)
        self.assertEqual(int(row['matched_ids'][0]),11)
        self.assertEqual(ledger.bindings[7],11)
    def test_invisible_history_ignored_and_rediscovery_allowed(self):
        c,sem,ins,sup,cls,masks,ledger=self.fixture(visible=False)
        cls.requires_grad_();row=supervised_frame(cls,masks,sem,ins,c,torch.ones(5,dtype=torch.bool),sup,ledger)
        row['classification'].backward();self.assertTrue(row['ignored_history'][0]);self.assertEqual(float(cls.grad[0].abs().sum()),0.)
        c,sem,ins,sup,cls,masks,ledger=self.fixture();masks[0]=.01
        row=supervised_frame(cls,masks,sem,ins,c,torch.ones(5,dtype=torch.bool),sup,ledger)
        self.assertEqual(int(row['matched_ids'][1]),11);self.assertEqual(int(row['matched_ids'][0]),0)
    def test_projection_controls_use_only_predicted_history(self):
        from unittest.mock import patch
        updater=PersistentStateUpdater(4,'P2a')
        for w in (1,2):updater.memory.commit(w,torch.ones(4),torch.zeros(3),torch.ones(21)/21,.8,0,True)
        geometry=dict(intrinsics=torch.eye(3)[None,None],c2w=torch.eye(4)[None,None],depth=torch.ones(1,1,2,2,1),input_rgb=torch.zeros(1,1,3,2,2),confidence=torch.ones(1,1,2,2))
        masks=torch.zeros(1,1,10,2,2);masks[0,0,1,0]=1;masks[0,0,2,1]=1
        rendered=dict(masks=masks,alpha=torch.ones(1,1,1,2,2),depth=torch.ones(1,1,1,2,2),rgb=torch.zeros(1,1,3,2,2))
        with patch('streamid.ome.decode_records',lambda *args:dict(gaussians=torch.zeros(1,1,14),channels=torch.zeros(1,1,10))):
            renderer=lambda *args:rendered
            args=([{}],geometry,None,renderer,None,1,8,2,2,.001)
            valid=updater.project_scene(*args)
            updater.prior_control='shuffle';shuffled=updater.project_scene(*args)
            self.assertTrue(torch.equal(valid['masks'][0],shuffled['masks'][1]));self.assertEqual(valid['ids'],shuffled['ids'])
            updater.prior_control='off';self.assertIsNone(updater.project_scene(*args))
    def test_padding_does_not_change_labels_or_loss(self):
        c,sem,ins,sup,cls,masks,ledger=self.fixture()
        a=supervised_frame(cls,masks,sem,ins,c,torch.ones(5,dtype=torch.bool),sup,ledger)
        filler=torch.full((3,21),-1e4);filler[:,-1]=0
        b=supervised_frame(torch.cat((cls,filler)),torch.cat((masks,torch.zeros(3,2,2))),sem,ins,c,torch.tensor([True]*5+[False]*3),sup,ledger)
        for key in ('classification','mask_bce','mask_dice'):torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    def test_final_transition_commits_each_ID_once(self):
        from unittest.mock import patch
        from streamid.identity import ObjectMemory
        from ugo_model import GuidedModel
        c=Config(id_slots=8,children=1,image_size=2,backbone_size=2)
        class Renderer:
            def __call__(self,gs,features,poses,k):
                return dict(masks=features.transpose(1,2).reshape(1,1,5,2,2),alpha=torch.ones(1,1,1,2,2))
        class OME:
            def append(self,records,record,reconstruction):return records+[record],None,{}
        updater=PersistentStateUpdater(4,'P1a');memory=ObjectMemory();memory.used={7}
        model=SimpleNamespace(c=c,renderer=Renderer(),objects=SimpleNamespace(persistent_state=updater),memory=memory,time=0,scene_records=[],ome=OME(),reconstruction=None)
        meta=dict(stuff_indices=(3,4),persistent_ids=(7,),num_superpoints=2,proposed_ids=torch.tensor([7,7,7,-1,-1]),association_confidence=torch.tensor([1.,.8,.7,1.,1.]),query_centers=torch.zeros(5,3),observation_id_log_probs=torch.zeros(2,9))
        classes=torch.full((1,1,5,21),-10.);classes[0,0,0:2,2]=10;classes[0,0,2,3]=10
        membership=torch.tensor([[.99,.99,.01,0.,0.],[.99,.99,.01,0.,0.],[.01,.01,.99,0.,0.],[.01,.01,.99,0.,0.]])
        result=dict(object_tokens=torch.randn(1,1,5,4),class_logits=classes,gaussian_membership=membership[None,None],gaussians=torch.zeros(1,1,4,14),query_support=[meta],query_valid=torch.ones(1,1,5,dtype=torch.bool),geometry=dict(intrinsics=torch.eye(3)[None,None],c2w=torch.eye(4)[None,None]))
        with patch('ugo_model.record_from_frame',lambda result,t,channels,*args:dict(channels=channels)):
            out=GuidedModel.transition(model,result)
        ids=out['global_ids'][out['local_prediction']['kept']]
        self.assertEqual(len(ids),2);self.assertEqual(ids.unique().numel(),2)
        self.assertEqual(meta['duplicate_commits'],0);self.assertEqual(len(updater.memory.states),2)
    def decoder_fixture(self):
        c=Config(tokens_per_frame=4,children=2,feature_dim=16,reconstruction_dim=16,object_dim=16,object_layers=1,object_heads=4,object_superpoint_dim=8,checkpoint_blocks=False,id_feature_dim=8,id_slots=8)
        obj=Objects(c).eval()
        def init(memory,geometry,clouds):
            obj.last_query_support=[dict(source_indices=torch.arange(4),source_superpoint_ids=torch.tensor([0,0,1,1]),num_superpoints=2,stuff_indices=(2,3))]
            obj.last_centers=torch.zeros(4,3)
            seed=torch.arange(64,dtype=torch.float32).reshape(1,4,16)/64
            return seed,torch.zeros_like(seed),[2]
        obj.initialize_queries=init
        geom=dict(features=[torch.randn(1,1,4,16) for _ in range(4)],grid=(2,2),input_rgb=torch.rand(1,1,3,2,2))
        head=ExplicitIdentity(c,nn.Sequential(nn.LayerNorm(16),nn.Linear(16,8)).state_dict()).eval().requires_grad_(False)
        return c,obj,geom,head
    def test_p0_numerical_parity(self):
        c,obj,geom,head=self.decoder_fixture();ref=P0Objects(c).eval();ref.load_state_dict(obj.state_dict())
        # Initializer is a structural fixture; both decoders receive identical
        # support and slots. No baseline weights are changed.
        def init(*args):
            ans=obj.initialize_queries(*args);ref.last_query_support=obj.last_query_support;ref.last_centers=obj.last_centers;return ans
        ref.initialize_queries=init
        a=obj(geom,torch.arange(4)[None,None],[{}]);b=ref(geom,torch.arange(4)[None,None],[{}])
        for k in ('class_logits','token_membership','object_tokens'):torch.testing.assert_close(a[k],b[k],atol=0,rtol=0)
    def test_P2_without_prior_equals_paired_P1(self):
        for suffix in ('a','b'):
            c,obj,geom,head=self.decoder_fixture();obj.requires_grad_(False)
            a=PersistentStateUpdater(16,'P1'+suffix);b=PersistentStateUpdater(16,'P2'+suffix);b.load_state_dict(a.state_dict())
            for updater in (a,b):updater.memory.commit(1,torch.randn(16),torch.zeros(3),torch.ones(21)/21,.8,0,True)
            b.memory.states[1]=a.memory.states[1]
            r1=obj(geom,torch.arange(4)[None,None],[{}],a,head,None)
            r2=obj(geom,torch.arange(4)[None,None],[{}],b,head,None)
            for key in ('class_logits','token_membership','object_tokens'):torch.testing.assert_close(r1[key],r2[key],rtol=0,atol=0)
    def test_decoder_and_loss_integration_all_arms(self):
        for variant in ('P1a','P1b','P2a','P2b'):
            c,obj,geom,head=self.decoder_fixture();obj.requires_grad_(False)
            obj.persistent_state=PersistentStateUpdater(16,variant)
            rows=[]
            for t in range(2):
                prior=None
                if t and variant.startswith('P2'):
                    prior=dict(ids=(1,),soft=torch.ones(1,2,2)*.3,object_confidence=torch.tensor([.6]))
                out=obj(geom,torch.arange(4)[None,None],[{}],obj.persistent_state,head,prior)
                out['tokens']=torch.zeros(1,1,4,16);out['gaussians']=torch.zeros(1,1,8,14)
                out['query_support'][0]['committed_query_ids']={0:1}
                if t==0:obj.persistent_state.memory.commit(1,out['object_tokens'][0,0,0],torch.zeros(3),out['class_logits'][0,0,0].softmax(-1),.9,0,True)
                rows.append(out)
            result=merge_frame_results(rows)
            class MaskRenderer:
                def __call__(self,gs,features,c2w,k,**kwargs):
                    b,n,q=features.shape;mask=features.mean(1).reshape(b,1,q,1,1).expand(b,1,q,2,2)
                    return dict(masks=mask)
            supervision=dict(c2w=torch.eye(4).repeat(2,1,1),k=torch.eye(3).repeat(2,1,1),semantic=torch.tensor([[[2,2],[3,3]]]*2),instance=torch.tensor([[[11,11],[22,22]]]*2))
            model=SimpleNamespace(c=c,identity=head)
            terms,diag=understanding_loss(model,result,supervision,MaskRenderer())
            self.assertTrue(torch.isfinite(terms['total']));terms['total'].backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in obj.persistent_state.parameters()),variant)
            self.assertTrue(all(p.grad is None for n,p in obj.named_parameters() if not n.startswith('persistent_state.')))

if __name__=='__main__':unittest.main()
