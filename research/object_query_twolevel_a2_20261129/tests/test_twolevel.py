import os,sys,unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from screen.model import QueryModel
from screen.a2_understanding import Base,A2
from b2.config import Config
from test_contracts import frames


class TwoLevels(unittest.TestCase):
    def test_no_semantic_state_or_gru_and_expected_observation_sources(self):
        variant=os.environ.get('SCREEN_VARIANT','b2');c=Config(max_objects=3,dim=16,decoder_dim=16,semantic_dim=16,identity_dim=4,heads=2,image_size=8,min_mask_pixels=1)
        model=QueryModel(c,variant,nn.Identity());u=model.understanding
        self.assertFalse(any('semantic_update' in k or 'semantic_projection' in k for k,_ in model.named_parameters()))
        observed=[]
        reader=u.refine.cross if variant=='b2' else u.object_decoder[0]
        handle=reader.register_forward_pre_hook(lambda m,args:observed.append(args[1].shape[1]))
        source=frames()
        for f in source:f['decoded'].requires_grad_();f['anchor_latent']=f['decoded']
        if variant=='v4':
            # V4 generation must work without ANY 2D semantic/proposal features.
            for f in source:
                for key in ['semantic','proposal_cloud','masks','mask_scores','candidate_evidence','full_evidence']:f.pop(key)
            output,state=model(source)
            self.assertEqual(output[-1]['full']['token_membership'].shape,(1,4096,5))
            probs=output[-1]['full']['membership'].reshape(1,-1,16,5)
            torch.testing.assert_close(probs[:,:,0],probs[:,:,15]);torch.testing.assert_close(probs.sum(-1),torch.ones_like(probs[...,0]))
        else:
            first,_=u.current_proposals(source[0]);perturbed=dict(source[0],decoded=source[0]['decoded']+100,
                full_evidence=source[0]['full_evidence']+100)
            other,_=u.current_proposals(perturbed);torch.testing.assert_close(first.object_queries,other.object_queries)
            output,state=model(source)
        handle.remove()
        self.assertEqual(observed,[1024,2048,3072,4096] if variant=='v4' else [64]*4)
        self.assertNotIn('semantic',state)
        self.assertNotIn('semantic_state',output[0])
        loss=output[-1]['full']['membership'].square().mean();loss.backward()
        self.assertTrue(all(f['decoded'].grad is None for f in source),'Understanding must not backpropagate into reconstruction')
    def test_gs_equations_match_native_a2_and_invisible_fallback(self):
        # Use the ACTUAL A2 controller as the independent numerical reference.
        from tokengs.models.dynamic_panoptic_controller import DynamicPanopticController
        torch.manual_seed(30);controller=DynamicPanopticController()
        c=Config(dim=2048,semantic_dim=256,association_chunk_tokens=2)
        module=Base(c);mapping={'child_index':'child_index_embedding'}
        for name in ['ln_h','proj_h','proj_m','ln_x','W_mask_a','ln_mask_a','child_index','child_mlp','W_res']:
            getattr(module,name).load_state_dict(getattr(controller,mapping.get(name,name)).state_dict())
        gs=torch.rand(1,64,23);gs[...,4:7]=gs[...,4:7]*.01+.001
        decoded=torch.randn(1,4,2048);evidence=torch.randn(1,64,256);mass=torch.rand(1,64,1);mass[:,:16]=0
        grouped=gs.reshape(1,4,16,23);mu=grouped[...,:3].mean(2);radius=grouped[...,4:7].mean((2,3)).clamp_min(2.5e-5)
        ell=(mu-mu.mean(1,keepdim=True)).square().sum(-1).mean(-1).sqrt().clamp_min(.05)
        a=controller.encode_token(module.recon(decoded),mu,radius,ell);f=controller.ln_mask_a(controller.W_mask_a(a))
        local,_=controller.gaussian_child_features(a,f,gs,mu,radius)
        gate=mass/(mass+1);expected=gate*evidence+(1-gate)*local+.1*controller.W_res(local).tanh()
        actual=module.gs_features(gs,decoded,None,evidence,mass)
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        altered=module.gs_features(gs,decoded,None,evidence+20,mass)
        torch.testing.assert_close(actual[:,:16],altered[:,:16],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
