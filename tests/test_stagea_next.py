"""Mechanism and recipe tests for the authorized width/continuation experiments."""
import ast,unittest
from pathlib import Path
import torch
from stagea_next.wide import AnchorObjectLayer,WideController,WideMemory,geometry_bias
from stagea_next.transform import trainer,exporter
ROOT=Path(__file__).resolve().parents[1]

class WideTests(unittest.TestCase):
    def test_queries_read_anchors_not_image_and_detach_native(self):
        torch.manual_seed(11);layer=AnchorObjectLayer()
        with torch.no_grad():torch.nn.init.normal_(layer.anchor_attention.O.weight,std=.01)
        raw=torch.randn(1,12,1024,requires_grad=True);bridge=torch.nn.Linear(1024,1024);a=bridge(raw.detach());q=torch.randn(1,5,1024,requires_grad=True)
        mu=torch.randn(1,12,3);c=torch.randn(1,3,3);s=torch.ones(1,3,3);ell=torch.ones(1);mask=torch.nn.Linear(1024,1024);f=torch.randn(1,12,1024)
        args=(raw.detach(),a,mu,q,c,s,ell)
        first=layer(*args,torch.randn(1,7,256),mask,f,0);second=layer(*args,torch.randn(1,20,1024)*100,mask,f,0)
        torch.testing.assert_close(first['q'],second['q'],rtol=0,atol=0)
        changed=layer(raw.detach(),a+torch.randn_like(a)*.5,mu,q,c,s,ell,None,mask,f,0)
        self.assertGreater(float((first['q']-changed['q']).abs().max()),1e-5)
        first['q'][...,0].sum().backward();self.assertIsNone(raw.grad);self.assertGreater(float(bridge.weight.grad.abs().sum()),0)
        self.assertEqual(first['q'].shape,(1,5,1024));self.assertFalse(hasattr(layer,'image_attention'))
    def test_wide_heads_keep_16_children_and_unbounded_query_count(self):
        torch.manual_seed(1);m=WideController();h=torch.randn(1,7,1024);mu=torch.randn(1,7,3);radius=torch.ones(1,7);a=m.encode_token(h,mu,radius,torch.ones(1))
        g=torch.randn(1,112,23);g[...,4:7]=.01
        f,_=m.gaussian_child_features(a,a,g,mu,radius)
        self.assertEqual(f.shape,(1,112,1024));self.assertEqual(m.classify(torch.randn(1,23,1024))['p_class'].shape,(1,21,19))
        self.assertTrue(all(not hasattr(layer,'image_attention') for layer in m.layers.values()))
    def test_recipe_transforms_preserve_data_and_epoch_offset(self):
        t=trainer((ROOT/'experiments/stage_a_20261123_v1/A2/source/sprecon/train.py').read_text())
        self.assertIn("range(cfg['source_epochs'],cfg['source_epochs']+4)",t)
        self.assertIn("full_updates=cfg['source_updates']+step+1",t)
        self.assertIn("group['lr']=1e-5 if cfg['continuation']",t)
        self.assertIn("initialize_training(opt,saved,cfg,device)",t)
        e=exporter((ROOT/'experiments/stage_a_export_recovery_20261124_v1/A2/siu3r_protocol/export_original.py').read_text())
        self.assertIn("target_frames='novel'",e);self.assertIn("cfg['cumulative_updates']",e)
        self.assertIn("torch.equal",(ROOT/'stagea_next/runtime.py').read_text())
        ast.parse(t);ast.parse(e)
if __name__=='__main__':unittest.main()
