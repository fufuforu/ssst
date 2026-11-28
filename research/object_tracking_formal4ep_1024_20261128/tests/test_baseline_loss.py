import unittest
import torch
from torch.nn import functional as F
from b2.memory_losses import understanding_loss


class BaselineLoss(unittest.TestCase):
    def test_baseline_formula_and_instance_balancing(self):
        torch.manual_seed(37);n=4
        logits=torch.randn(1,n,19,requires_grad=True)
        mass=torch.rand(1,2,n+2,4,5,requires_grad=True)*.8+.1
        sem=torch.zeros(2,4,5,dtype=torch.long);inst=torch.zeros_like(sem)
        sem[:,:2]=2;inst[:,:2]=42;sem[:,2:]=3;inst[:,2:]=81
        mapping={0:42,1:42,2:81}
        pred=dict(class_logits=logits,p_class=logits.softmax(-1),active_mask=torch.ones(1,n,dtype=torch.bool))
        render=dict(region_mass=mass,semantic_scores=torch.rand(1,2,20,4,5))
        actual,_,_=understanding_loss(pred,render,dict(semantic=sem,instance=inst),[0,1],torch.tensor([42,81]),mapping,
                                      pixel_chunk=7,query_chunk=2,baseline=True)
        ce=F.cross_entropy(logits[0],torch.tensor([0,0,1,18]),reduction='none')
        classification=(ce[:2].mean()+ce[2]+.1*ce[3])/2.1
        flat=mass[0].permute(1,0,2,3).reshape(n+2,-1)
        y=torch.stack([(inst==42).flatten(),(inst==42).flatten(),(inst==81).flatten()]).float()
        p=flat[:3];bce=F.binary_cross_entropy(p,y,reduction='none').mean(-1)
        dice=1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1)
        thing=((bce+dice)[:2].mean()+(bce+dice)[2])/2
        stuff=sum(F.binary_cross_entropy(flat[n+i],(sem.flatten()==i).float())+
            1-(2*(flat[n+i]*(sem.flatten()==i)).sum()+1)/(flat[n+i].sum()+(sem.flatten()==i).sum()+1) for i in (0,1))/2
        expected=2*classification+5*thing+5*stuff
        torch.testing.assert_close(actual,expected)
        a=torch.autograd.grad(actual,(logits,mass),retain_graph=True)
        b=torch.autograd.grad(expected,(logits,mass))
        for x,y in zip(a,b):torch.testing.assert_close(x,y)
