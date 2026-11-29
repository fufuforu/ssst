import sys,types,unittest
from unittest.mock import patch
import torch
from torch import nn
from b2.source_location import install
install()
from screen.native import A2
from screen.joint import reconstruction_loss


class JointLoss(unittest.TestCase):
    def test_native_loss_metrics_units_and_perceptual_reuse(self):
        sys.path.insert(0,str(A2/'model_code'))
        core=types.ModuleType('native_scannet.core')
        core.ssim_loss=lambda a,b:(a-b).square().mean()
        core.visibility=lambda g,row,near:g.sum()*0
        core.chamfer=lambda a,b:a.sum()*0
        core.schedule=lambda phase,total:dict(lpips=.05 if phase else 0.,opacity=0.,chamfer=0.)
        class Renderer:
            def render(self,g,cam,bg,k):
                rgb=g[...,11:14].mean(1)[:,None,:,None,None].expand(-1,1,-1,8,8)
                return dict(images_pred=rgb,depths_pred=rgb.new_full((1,1,1,8,8),.3))
        class Perceptual(nn.Module):
            def __init__(self):super().__init__();self.calls=0
            def forward(self,a,b):self.calls+=1;return (a-b).square().mean()
        truth=dict(rgb=torch.full((7,3,8,8),.5),depth_m=torch.full((7,1,8,8),2.),
            c2w=torch.eye(4).repeat(7,1,1),intrinsics=torch.tensor([8.,8.,4.,4.]).repeat(7,1),
            novel_eligible=torch.ones(3,dtype=torch.bool))
        for phase in [0,2200]:
            x=torch.tensor(.3,requires_grad=True);outputs=[dict(full=dict(gaussians=x.expand(1,(t+1)*16,23)),solo=dict(gaussians=x.expand(1,16,23))) for t in range(4)]
            perceptual=Perceptual()
            previous=sys.modules.get('native_scannet.core');sys.modules['native_scannet.core']=core
            try:
                loss,metrics=reconstruction_loss(outputs,dict(supervision=truth),Renderer(),perceptual,phase)
            finally:
                if previous is None:sys.modules.pop('native_scannet.core',None)
                else:sys.modules['native_scannet.core']=previous
            # 16 full-scene views +3 Solo diagnostics; weighted LPIPS is reused.
            self.assertEqual(perceptual.calls,19)
            self.assertIn('train/recon/novel_ssim',metrics['metrics'])
            self.assertIn('train/recon/solo_lpips',metrics['metrics'])
            self.assertAlmostEqual(metrics['metrics']['train/recon/current_depth_absrel'],0.,places=6)
            loss.backward();self.assertGreater(float(x.grad.abs()),0.)


if __name__=='__main__':unittest.main()
