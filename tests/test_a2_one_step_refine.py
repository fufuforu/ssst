import unittest
import torch
from stagea_refine.network import Refiner,observation_maps,project

class OneStep(unittest.TestCase):
 def data(self):
  torch.manual_seed(7);g=torch.zeros(1,8,23);g[...,2]=.15;g[...,3]=.5;g[...,4:7]=.003;g[...,7]=1;g.requires_grad_()
  rgb=torch.rand(1,2,3,8,8);c2w=torch.eye(4).repeat(1,2,1,1);k=torch.tensor([[[8.,8.,4.,4.]]*2]);depth=torch.full((1,2,1,8,8),.15);alpha=torch.ones_like(depth);r=dict(images_pred=rgb*.8,depths_pred=depth,alphas_pred=alpha)
  maps,_,_=observation_maps(rgb,r,c2w,k);s=dict(q=torch.randn(1,4,256,requires_grad=True),membership=torch.rand(1,8,4,requires_grad=True),p_class=torch.randn(1,2,19).softmax(-1),centers=torch.zeros(1,2,3),scales=torch.ones(1,2,3)*.1,things=2)
  return (g,maps,c2w.transpose(-1,-2),k,depth,alpha,s)
 def model(self,understanding):
  torch.manual_seed(5);return Refiner(understanding)
 def test_parameter_match_identity_and_initial_weights(self):
  a=self.model(False);b=self.model(True);self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
  self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
  data=self.data()
  for m in [a,b]:
   out,stats=m(*data);self.assertTrue(torch.equal(out,data[0]));self.assertGreater(stats['visible_fraction'],0)
 def test_true_understanding_changes_updates_but_zero_slot_does_not(self):
  data=self.data();s=dict(data[-1]);s['q']=s['q']+3*torch.randn_like(s['q']);changed=data[:-1]+(s,)
  for flag in [False,True]:
   m=self.model(flag);torch.nn.init.normal_(m.mlp[-1].weight,std=.1)
   x,_=m(*data);y,_=m(*changed)
   if flag:self.assertGreater(float((x-y).abs().max()),0)
   else:self.assertTrue(torch.equal(x,y))
 def test_gradient_isolation_bounds_and_unchanged_attributes(self):
  data=self.data();m=self.model(True);torch.nn.init.normal_(m.mlp[-1].weight,std=.1);out,_=m(*data);out.sum().backward()
  self.assertIsNone(data[0].grad);self.assertIsNone(data[-1]['q'].grad);self.assertIsNone(data[-1]['membership'].grad)
  self.assertTrue(torch.isfinite(m.encoder[0].weight.grad).all());self.assertGreater(float(m.query_projection[1].weight.grad.norm()),0)
  self.assertTrue(torch.equal(out[...,4:11],data[0][...,4:11]));self.assertTrue(torch.equal(out[...,14:],data[0][...,14:]));self.assertTrue(((out[...,3]>=0)&(out[...,3]<=1)).all())
  self.assertLessEqual(float((out[...,:3]-data[0][...,:3]).abs().max()),.00301)
 def test_no_visible_support_means_no_update(self):
  args=list(self.data());args[5]=args[5]*0;m=self.model(True);torch.nn.init.normal_(m.mlp[-1].weight,std=.1);out,stats=m(*args);self.assertTrue(torch.equal(out,args[0]));self.assertEqual(stats['visible_fraction'],0)
 def test_camera_projection_pixel_centers(self):
  args=self.data();g=args[0].detach().clone();g[...,0]=(.5-4)/8*.15;g[...,1]=(.5-4)/8*.15
  grid,z,valid=project(g,args[2],args[3],8,8);torch.testing.assert_close(grid,torch.full_like(grid,-.875));self.assertTrue(valid.all())
if __name__=='__main__':unittest.main()
