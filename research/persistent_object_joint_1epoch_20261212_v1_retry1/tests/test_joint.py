import copy,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from torch.utils.data.distributed import DistributedSampler
from joint_model import JointModel,attach_arm,DirectUpdate
from common import core_hash
from streamid.config import Config
from streamid.persistent_state import PersistentStateUpdater
from streamid.checkpoint_shards import training_budget,save_sharded,load_sharded
import test_persistent_state as fixtures

ROOT=Path(__file__).resolve().parents[1]

class MockBackbone(nn.Module):
    def __init__(self):
        super().__init__();self.teacher=nn.Linear(1,1).requires_grad_(False);self.student_camera=nn.Linear(1,1);self.student_depth=nn.Linear(1,1)
    def reset(self):pass
    def forward(self,images,streaming=False):
        x=images.mean().reshape(1,1)
        return dict(signal=self.student_camera(x)+self.student_depth(x)+self.teacher(x))

def small_model(arm):
    torch.manual_seed(42)
    c=Config(feature_dim=16,reconstruction_dim=16,reconstruction_heads=4,reconstruction_layers=1,color_layers=1,
        object_dim=16,object_heads=4,object_layers=1,object_superpoint_dim=8,id_feature_dim=32,id_dim=32,id_head_dim=8,id_layers=1,
        id_slots=8,id_relative_time_length=16,tokens_per_frame=4,children=2,image_size=2,backbone_size=2,ome_group_dim=16)
    c.epochs=1
    return attach_arm(JointModel(c,MockBackbone()),arm)

class JointTests(unittest.TestCase):
    def test_full_gradient_runtime_policy(self):
        from common import seed
        seed(deterministic=False);self.assertFalse(torch.are_deterministic_algorithms_enabled())
        a=torch.rand(4);seed(deterministic=False);self.assertTrue(torch.equal(a,torch.rand(4)))
        seed()
    def test_shared_core_initialization_and_train_range(self):
        hashes=[];random_after=[]
        for arm in ('A','B','C'):
            model=small_model(arm);hashes.append(core_hash(model));random_after.append(torch.rand(3));model.train()
            self.assertFalse(model.backbone.teacher.training)
            self.assertTrue(model.backbone.student_camera.training);self.assertTrue(model.reconstruction.training);self.assertTrue(model.identity.training)
            self.assertTrue(all(p.requires_grad for n,p in model.named_parameters() if not n.startswith('backbone.teacher.')))
        self.assertEqual(len(set(hashes)),1)
        for x in random_after[1:]:self.assertTrue(torch.equal(random_after[0],x))

    def test_forward_keeps_student_and_reconstruction_gradients(self):
        model=small_model('A')
        class Recon(nn.Module):
            def __init__(self):super().__init__();self.scale=nn.Parameter(torch.ones(1))
            def forward(self,g):return dict(tokens=(self.scale*g['signal']).reshape(1,1,1,1),anchor_source=torch.zeros(1,1,1,dtype=torch.long),object_superpoint_clouds=[{}])
        class Objects(nn.Module):
            persistent_state=None
            def forward(self,*args,**kwargs):return dict(object_tokens=torch.zeros(1,1,1,1))
        model.reconstruction=Recon();model.objects=Objects();model.train()
        result=model.forward_frame(torch.ones(1,1,3,2,2));self.assertTrue(result['tokens'].requires_grad)
        result['tokens'].sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.backbone.student_camera.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.backbone.student_depth.parameters()))
        self.assertIsNotNone(model.reconstruction.scale.grad);self.assertTrue(all(p.grad is None for p in model.backbone.teacher.parameters()))

    def test_B_C_identical_initial_output_with_and_without_history(self):
        for historical in (False,True):
            outputs=[]
            for arm in ('B','C'):
                torch.manual_seed(99);c,obj,geom,head=fixtures.Tests().decoder_fixture()
                model=SimpleNamespace(c=c,objects=obj);attach_arm(model,arm)
                if historical:obj.persistent_state.memory.commit(1,torch.arange(16).float()/16,torch.zeros(3),torch.ones(21)/21,.8,0,True)
                outputs.append(obj(geom,torch.arange(4)[None,None],[{}],obj.persistent_state,head,None))
            for key in ('object_tokens','class_logits','token_membership'):torch.testing.assert_close(outputs[0][key],outputs[1][key],rtol=0,atol=0)

    def test_C_residual_receives_gradient_from_identity_initialization(self):
        torch.manual_seed(99);c,obj,geom,head=fixtures.Tests().decoder_fixture();model=SimpleNamespace(c=c,objects=obj);attach_arm(model,'C')
        out=obj(geom,torch.arange(4)[None,None],[{}],obj.persistent_state,head,None);out['object_tokens'].square().mean().backward()
        self.assertGreater(float(obj.persistent_state.delta[-1].weight.grad.abs().sum()),0.)
        self.assertEqual(sum(p.numel() for p in DirectUpdate().parameters()),0)
        self.assertEqual(sum(p.numel() for p in PersistentStateUpdater(2048,'P1b').parameters()),2506753)

    def test_one_epoch_sampler_and_checkpoint_budget(self):
        sampler=[list(DistributedSampler(range(8337),num_replicas=8,rank=r,seed=42,drop_last=False)) for r in range(8)]
        self.assertTrue(all(len(x)==1043 for x in sampler));all_indices=[i for rows in sampler for i in rows]
        self.assertEqual(len(set(all_indices)),8337);self.assertEqual(len(all_indices)-len(set(all_indices)),7)
        self.assertEqual(training_budget(dict(epochs=1),8),1043);self.assertEqual(training_budget(dict(epochs=4),8),4172)

    def test_checkpoint_arm_guard_and_cpu_roundtrip(self):
        class Tiny(nn.Module):
            def __init__(self):super().__init__();self.arm='A';self.weight=nn.Parameter(torch.ones(2))
        model=Tiny();adam=torch.optim.AdamW(model.parameters());model.weight.square().sum().backward();adam.step()
        optimizer=SimpleNamespace(optim=adam,param_groups=adam.param_groups);config=dict(epochs=1)
        with tempfile.TemporaryDirectory(dir=ROOT/'runtime/tmp') as directory:
            run=Path(directory)
            with patch('streamid.checkpoint_shards.dist.get_world_size',return_value=8),patch('streamid.checkpoint_shards.dist.barrier'):
                for rank in list(range(1,8))+[0]:
                    with patch('streamid.checkpoint_shards.dist.get_rank',return_value=rank):save_sharded(run,model,optimizer,1,0,1,'pinned',config,dict(test=True))
                self.assertEqual(json.loads((run/'CHECKPOINT.json').read_text())['budget'],1043)
                expected=model.weight.detach().clone()
                with torch.no_grad():model.weight.add_(1)
                with patch('streamid.checkpoint_shards.dist.get_rank',return_value=0):
                    load_sharded(run,model,optimizer,'pinned',config);self.assertTrue(torch.equal(model.weight,expected))
                    model.arm='B'
                    with self.assertRaises(AssertionError):load_sharded(run,model,optimizer,'pinned',config)

if __name__=='__main__':unittest.main()
