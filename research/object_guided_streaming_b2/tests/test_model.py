# SPDX-License-Identifier: Apache-2.0
import unittest
import torch
from torch import nn
from b2.config import Config
from b2.model import Model
from streaming_v1.encoders import CompactEncoder
from streaming_v1.rendering import ReferenceRenderer
from streaming_v1.state import SpatialState


class Initializer(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;self.features=nn.Linear(c.dim,c.dim);self.app=nn.Linear(c.dim,c.semantic_dim)
    def forward(self,image,encoded,frame,points,depth):
        c=self.c;n=c.tokens_per_frame;ids=torch.arange(n,device=image.device)
        f=self.features(frame[:,:n]);xyz=points.reshape(1,-1,3)[:,ids]
        return SpatialState(f,ids[None],xyz,xyz.new_full((1,n,1),.02),self.app(f),
                            torch.ones(1,n,device=image.device,dtype=torch.bool),torch.zeros(1,n,device=image.device,dtype=torch.long)),ids


class Decoder(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;self.fc=nn.Linear(c.dim,16*23)
    def forward(self,spatial,frame):
        raw=self.fc(spatial.latent_tokens).reshape(1,-1,16,23)
        identity=raw.new_tensor([1.,0.,0.,0.])
        gs=torch.cat((spatial.anchor_centers[:,:,None]+.01*raw[...,:3],raw[...,3:4].sigmoid(),
                      raw[...,4:7].sigmoid()*.01,torch.nn.functional.normalize(raw[...,7:11]+identity,dim=-1),
                      raw[...,11:].tanh()),-1).flatten(1,2)
        return gs,spatial.latent_tokens


def fixture():
    from types import SimpleNamespace
    c=Config(tokens_per_frame=4,max_objects=3,dim=16,visual_dim=16,decoder_dim=16,semantic_dim=16,
             identity_dim=4,heads=2,image_size=8,recurrent_blocks=2,min_mask_pixels=1)
    enc=CompactEncoder(SimpleNamespace(visual_dim=16,semantic_dim=16,patch_grid=2))
    return Model(c,enc,ReferenceRenderer(8),Initializer(c),Decoder(c))


class Pipeline(unittest.TestCase):
    def test_rejected_candidates_receive_solo_gradient(self):
        torch.manual_seed(13);model=fixture();actual=model.admission
        def reject_after_first(*args,**kwargs):
            keep,stats=actual(*args,**kwargs)
            return (keep if args[1] is None else torch.zeros_like(keep)),stats
        model.admission=reject_after_first
        rgb=torch.rand(1,2,3,8,8);k=torch.tensor([8.,8.,4.,4.]).repeat(1,2,1)
        outputs,state=model(rgb,k)
        self.assertFalse(bool(outputs[1]['accepted'].any()))
        self.assertEqual(outputs[1]['num_tokens'],4)
        candidate=outputs[1]['candidate_spatial'].latent_tokens;candidate.retain_grad()
        outputs[1]['solo']['gaussians'].sum().backward()
        self.assertGreater(float(candidate.grad.abs().sum()),0)

    def test_full_bptt_rejected_solo_gradient_and_parent_indices(self):
        torch.manual_seed(3);model=fixture()
        rgb=torch.rand(1,3,3,8,8);k=torch.tensor([8.,8.,4.,4.]).repeat(1,3,1)
        outputs,state=model(rgb,k)
        self.assertEqual(model.encoder.calls,3)
        first=outputs[0]['candidate_spatial'].latent_tokens;first.retain_grad()
        solo=outputs[-1]['candidate_spatial'].latent_tokens;solo.retain_grad()
        loss=outputs[-1]['full']['gaussians'].sum()+outputs[-1]['solo']['gaussians'].sum()
        loss.backward()
        self.assertIsNotNone(first.grad);self.assertGreater(float(first.grad.abs().sum()),0)
        self.assertIsNotNone(solo.grad);self.assertGreater(float(solo.grad.abs().sum()),0)
        for out in outputs:
            self.assertEqual(out['num_gaussians'],out['num_tokens']*16)
            parent=out['full']['parent_token_ids']
            self.assertEqual(parent.numel(),out['num_gaussians'])
            self.assertTrue(torch.equal(parent.reshape(-1,16),parent.reshape(-1,16)[:,:1].expand(-1,16)))
        self.assertFalse(any('gaussian' in key.lower() for key in state.__dataclass_fields__))

    def test_causality_and_state_restoration(self):
        import io
        from b2.state import State
        torch.manual_seed(4);model=fixture().eval()
        rgb=torch.rand(1,3,3,8,8);k=torch.tensor([8.,8.,4.,4.]).repeat(1,3,1)
        with torch.no_grad():
            outputs,state=model(rgb,k)
            changed=rgb.clone();changed[:,2]=0
            altered,_=model(changed,k)
            torch.testing.assert_close(outputs[0]['full']['gaussians'],altered[0]['full']['gaussians'])
            torch.testing.assert_close(outputs[1]['full']['gaussians'],altered[1]['full']['gaussians'])
            first,checkpoint=model.step(rgb[:,0],k[:,0])
            stream=io.BytesIO();checkpoint.save(stream);stream.seek(0)
            second,restored=model.step(rgb[:,1],k[:,1],State.load(stream))
            torch.testing.assert_close(outputs[1]['full']['gaussians'],second['full']['gaussians'])


if __name__=='__main__':unittest.main()
