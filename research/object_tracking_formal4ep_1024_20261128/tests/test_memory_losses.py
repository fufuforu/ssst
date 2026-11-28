import unittest
import torch
from b2.memory_losses import understanding_loss
from tests.legacy_understanding import understanding_loss as reference


class MemoryLosses(unittest.TestCase):
    def check_case(self,proposal=False,empty=False,inactive=False):
        torch.manual_seed(73)
        n=5;v=3;h=7;w=9
        mass=torch.rand(1,v,n+2,h,w,requires_grad=True)
        semantic=torch.rand(1,v,20,h,w,requires_grad=True)
        logits=torch.randn(1,n,19,requires_grad=True)
        active=torch.tensor([[True,False,True,True,False]]) if inactive else torch.ones(1,n,dtype=torch.bool)
        pred=dict(class_logits=logits,p_class=logits.softmax(-1),active_mask=active)
        sem=torch.zeros(v,h,w,dtype=torch.long);inst=torch.zeros_like(sem)
        sem[:,:3,:3]=2;inst[:,:3,:3]=42
        sem[:,3:6,3:6]=3;inst[:,3:6,3:6]=81
        sem[:,-1,-1]=255
        if empty:sem[:]=255
        truth=dict(semantic=sem,instance=inst);ids=torch.tensor([42,81])
        render=dict(region_mass=mass,semantic_scores=semantic)
        mapping={0:42,2:81} if proposal else None
        expected,m1,_=reference(pred,render,truth,list(range(v)),ids,mapping)
        grads=torch.autograd.grad(expected,(mass,semantic,logits),retain_graph=True,allow_unused=True)
        views=[{key:value[:,i:i+1] for key,value in render.items()} for i in range(v)]
        actual,m2,_=understanding_loss(pred,views,truth,list(range(v)),ids,mapping,
                                      pixel_chunk=11,query_chunk=2,checkpoint_loss=True)
        self.assertEqual(m1,m2)
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-5)
        got=torch.autograd.grad(actual,(mass,semantic,logits),allow_unused=True)
        for g,e in zip(got,grads):
            if e is None:self.assertIsNone(g)
            else:torch.testing.assert_close(g,e,rtol=3e-5,atol=3e-6)

    def test_hungarian_values_assignments_and_gradients(self):self.check_case(inactive=True)
    def test_proposal_values_and_gradients(self):self.check_case(proposal=True)
    def test_no_valid_pixels(self):self.check_case(empty=True)


if __name__=='__main__':unittest.main()
