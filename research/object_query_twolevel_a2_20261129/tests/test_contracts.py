import inspect,json,os,unittest,sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from torch import nn
from screen.metrics import Segmentation,Streaming
from screen.model import QueryModel,FeatureRenderer,screen_loss
from b2.config import Config
from screen.native import SceneDecoder,ROOT,A2


class Metrics(unittest.TestCase):
    def test_void_prediction_is_false_negative(self):
        m=Segmentation();g=np.full((1,4,4),19);i=np.ones_like(g)
        m.add(np.full_like(g,20),np.zeros_like(i),g,i,{})
        result=m.result();self.assertEqual(result['semantic_mIoU'],0.);self.assertEqual(result['AP50'],0.)
    def test_perfect_scene_and_reappearance(self):
        m=Segmentation();g=np.full((1,4,4),2);i=np.full_like(g,77);p=np.full_like(g,3)
        m.add(g,p,g,i,{3:.9});self.assertEqual(m.result()['AP50'],1.);self.assertEqual(m.result()['panoptic_PQ'],1.)
        s=Streaming();s.add(g,p,g,i);s.add(np.full_like(g,20),p*0,np.full_like(g,20),i*0);s.add(g,p,g,i)
        self.assertEqual(s.checks,1);self.assertEqual(s.switches,0);self.assertEqual(len(s.matched_gt),1)
    def test_no_detections_cannot_claim_identity_success(self):
        s=Streaming();g=np.full((1,4,4),2);i=np.ones_like(g)
        s.add(g,np.zeros_like(g),g,i);self.assertEqual(s.checks,0);self.assertEqual(len(s.matched_gt),0)


class FeatureNative(nn.Module):
    def render_feature_channels(self,g,m,v,k):
        weights=g[...,0].sigmoid();weights=weights/weights.sum(1,keepdim=True)
        images=torch.einsum('bgc,bg->bc',m,weights)[:,None,:,None,None].expand(-1,1,-1,8,8)
        return dict(images_pred=images,alphas_pred=images.new_ones(1,1,1,8,8))


class FeatureContracts(unittest.TestCase):
    def test_bf16_heads_and_loss_only_gradients_match_full_assembly(self):
        sys.path.insert(0,str(A2/'model_code'))
        torch.manual_seed(42);renderer=FeatureRenderer(FeatureNative())
        p=torch.randn(1,3,19,requires_grad=True);m=torch.randn(1,5,5,requires_grad=True)
        pred=dict(gaussians=torch.randn(1,5,23),membership=m.sigmoid().bfloat16(),p_class=p.softmax(-1).bfloat16(),
            active_mask=torch.ones(1,3,dtype=torch.bool),object_ids=torch.arange(3)[None])
        camera=torch.eye(4)[None,None];k=torch.tensor([[[8.,8.,4.,4.]]])
        full=renderer.render_scene(pred,camera,k,assemble=True)
        loss=renderer.render_scene(pred,camera,k,assemble=False)
        self.assertEqual(full['semantic_scores'].dtype,torch.float32)
        self.assertIn('panoptic_semantic',full);self.assertNotIn('panoptic_semantic',loss)
        a=torch.autograd.grad(full['semantic_scores'].square().mean()+full['region_mass'].square().mean(),(p,m),retain_graph=True)
        b=torch.autograd.grad(loss['semantic_scores'].square().mean()+loss['region_mass'].square().mean(),(p,m))
        for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)


def frames():
    rows=[]
    for t in range(4):
        center=torch.randn(1,1024,3)*.02;center[...,2]+=.3
        gs=torch.zeros(1,16384,23);gs[...,:3]=center.repeat_interleave(16,1);gs[...,3]=.7;gs[...,4:7]=.01;gs[...,7]=1
        cloud=dict(points=torch.randn(32,3)*.03,features=torch.randn(32,16),scale=torch.tensor(.3),origin=torch.zeros(1,3),
            point_superpoint_ids=torch.arange(32)%3,source_indices=torch.arange(32),source_to_point=torch.arange(32))
        rows.append(dict(proposal_cloud=cloud,gs=gs,decoded=torch.randn(1,1024,16),anchor_latent=torch.randn(1,1024,16),
            centers=center,radii=torch.full((1,1024,1),.02),camera=torch.eye(4)[None],k=torch.tensor([[8.,8.,4.,4.]]),
            semantic=torch.randn(1,16,8,8),masks=torch.ones(1,8,8,dtype=torch.bool),mask_scores=[1.],
            depth=torch.full((1,1,8,8),.3),pointmap=torch.full((1,8,8,3),.3),
            candidate_evidence=torch.randn(1,16384,16),candidate_mass=torch.ones(1,16384,1),
            full_evidence=torch.randn(1,(t+1)*16384,16),full_mass=torch.ones(1,(t+1)*16384,1)))
    return rows


class Queries(unittest.TestCase):
    def test_original_criteria_work_on_frozen_scene_outputs(self):
        sys.path.insert(0,str(A2/'model_code'));variant=os.environ.get('SCREEN_VARIANT','b2');torch.manual_seed(9)
        c=Config(tokens_per_frame=1024,max_objects=3,dim=16,visual_dim=16,decoder_dim=16,semantic_dim=16,
            identity_dim=4,heads=2,image_size=8,recurrent_blocks=2,min_mask_pixels=1)
        model=QueryModel(c,variant,FeatureRenderer(FeatureNative()));out,_=model(frames())
        truth=dict(c2w=torch.eye(4).repeat(7,1,1),intrinsics=torch.tensor([8.,8.,4.,4.]).repeat(7,1),
            rgb=torch.zeros(7,3,8,8),depth_m=torch.ones(7,1,8,8),semantic=torch.full((7,8,8),2,dtype=torch.long),
            instance=torch.full((7,8,8),42,dtype=torch.long),novel_eligible=torch.ones(3,dtype=torch.bool))
        loss,metrics=screen_loss(model,out,dict(supervision=truth),0,128)
        self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum())>0 for p in model.parameters()))
        self.assertFalse(any(k.endswith('_psnr') for k in metrics),'No fabricated reconstruction PSNR')
    def test_four_frame_bptt_and_no_admission(self):
        variant=os.environ.get('SCREEN_VARIANT','b2');torch.manual_seed(7)
        c=Config(tokens_per_frame=1024,max_objects=3,dim=16,visual_dim=16,decoder_dim=16,semantic_dim=16,
            identity_dim=4,heads=2,image_size=8,recurrent_blocks=2,min_mask_pixels=1)
        c.birth_threshold=0. if variant!='v4' else .5
        model=QueryModel(c,variant,nn.Identity());source=frames();outputs,state=model(source)
        self.assertEqual([o['num_gaussians'] for o in outputs],[16384,32768,49152,65536])
        self.assertEqual(int(state['spatial'].token_ids.unique().numel()),4096)
        self.assertTrue(all(bool(o['accepted'].all()) for o in outputs))
        g=torch.autograd.grad(outputs[-1]['full']['membership'].square().mean(),outputs[0]['object_queries'])[0]
        self.assertGreater(float(g.abs().sum()),0.)
        self.assertNotIn('semantic',state)
        self.assertFalse(any('semantic_update' in name for name,_ in model.named_parameters()))
        self.assertEqual(list(inspect.signature(model.forward).parameters),['frames','reconstruction','initial_state'])
        with torch.no_grad():
            whole,_=model(source)
            _,middle=model(source[:2])
            import io
            stream=io.BytesIO();torch.save(middle,stream);stream.seek(0)
            middle=torch.load(stream,map_location='cpu',weights_only=False)
            tail,resumed=model(source[2:],initial_state=middle)
            self.assertEqual(middle['step'],2);self.assertEqual(len(middle['gs_parts']),2)
            self.assertEqual(resumed['step'],4)
            torch.testing.assert_close(tail[-1]['full']['membership'],whole[-1]['full']['membership'])
            self.assertTrue(torch.equal(tail[-1]['full']['object_ids'],whole[-1]['full']['object_ids']))
        if variant=='v4':
            for o in outputs:self.assertTrue(torch.equal(o['full']['object_ids'],outputs[0]['full']['object_ids']))
    def test_cohort_is_scene_disjoint_and_preserves_original_windows(self):
        cohort=json.loads((ROOT/'cohort.json').read_text())
        train={x['record']['scene'].split('_')[0] for x in cohort['train']};val={x['record']['scene'].split('_')[0] for x in cohort['val']}
        self.assertEqual(len(train),64);self.assertEqual(len(val),24);self.assertFalse(train&val)
        for items in cohort.values():
            for row in items:
                r=row['record'];self.assertTrue(all(r['context'][i]<r['target'][i]<r['context'][i+1] for i in range(3)))


class Block(nn.Module):
    def __init__(self):super().__init__();self.projection=nn.Linear(8,8)
    def forward(self,x,k,v):return x+self.projection(k.mean(1,keepdim=True)+v.mean(1,keepdim=True))


class TinyNative(nn.Module):
    def __init__(self):
        super().__init__();self.gs_tokens=nn.Parameter(torch.randn(1024,8)*.02);self.post_rgb_gs_tokens=nn.Parameter(torch.randn(1024,8)*.02)
        self.anchor_content=nn.Linear(7,8);self.anchor_visual=nn.Linear(8,8)
        self.enc_dec_backbone=nn.Module();self.enc_dec_backbone.decoder_blocks=nn.ModuleList([Block()])
        self.post_rgb_decoder_blocks=nn.ModuleList([Block()]);self.geometry=nn.Linear(8,16*10);self.rgb=nn.Linear(8,16*13)
    def _decode_partial_gaussians_at(self,token,mu,radius):
        raw=self.geometry(token).reshape(1,-1,16,10)
        xyz=mu[:,:,None]+radius[:,:,None,None]*raw[...,:3]
        shape=torch.cat((raw[...,3:6].sigmoid()*.01,torch.nn.functional.normalize(raw[...,6:10],dim=-1)),-1)
        return torch.cat((xyz,shape),-1).flatten(1,2)
    def _post_output(self,token):return self.rgb(token).reshape(1,-1,13)
    def _activate_post_output(self,raw):return raw[...,:12].tanh(),raw[...,12:].sigmoid()


class NativeContracts(unittest.TestCase):
    def test_a2_anchor_content_xyz_normalization(self):
        torch.manual_seed(31);native=TinyNative();decoder=SceneDecoder(native);seen=[]
        native.anchor_content.register_forward_pre_hook(lambda m,args:seen.append(args[0]))
        latent=SimpleNamespace(eye_token=torch.randn(1,8),keys=torch.randn(1,5,8),values=torch.randn(1,5,8),
            post_rgb_keys=torch.randn(1,5,8),post_rgb_values=torch.randn(1,5,8))
        seed=dict(mu=torch.randn(1,1024,3),radius=torch.full((1,1024),.1),color=torch.rand(1,1024,3),visual=torch.randn(1,1024,8))
        decoder(latent,seed)
        mu=seed['mu'];origin=mu.mean(1,keepdim=True)
        ell=(mu-origin).square().sum(-1).mean(-1).sqrt().clamp_min(.2)
        torch.testing.assert_close(seen[0][...,:3],(mu-origin)/ell[:,None,None])

    def test_rgb_context_distinct_and_historical_tokens_propagate(self):
        torch.manual_seed(31);native=TinyNative();decoder=SceneDecoder(native)
        latent=SimpleNamespace(eye_token=torch.randn(1,8),keys=torch.randn(1,5,8),values=torch.randn(1,5,8),
            post_rgb_keys=torch.randn(1,5,8),post_rgb_values=torch.randn(1,5,8))
        seed=dict(mu=torch.randn(1,1024,3),radius=torch.full((1,1024),.1),color=torch.rand(1,1024,3),visual=torch.randn(1,1024,8))
        gs,token,state=decoder(latent,seed)
        changed=SimpleNamespace(**vars(latent));changed.post_rgb_keys=latent.post_rgb_keys+3
        other,_,_=decoder(changed,seed)
        torch.testing.assert_close(gs[...,:3],other[...,:3],rtol=0,atol=0)
        self.assertGreater(float((gs[...,11:]-other[...,11:]).abs().sum()),0)
        sizes=[gs.shape[1]]
        for _ in range(3):gs,_,state=decoder(latent,seed,state);sizes.append(gs.shape[1])
        self.assertEqual(sizes,[16384,32768,49152,65536])
        g=torch.autograd.grad(gs.square().mean(),token)[0];self.assertGreater(float(g.abs().sum()),0)


if __name__=='__main__':unittest.main()
