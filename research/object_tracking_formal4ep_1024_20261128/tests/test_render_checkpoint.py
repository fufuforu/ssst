import unittest
import torch
from b2.rendering import Renderer


class Native(torch.nn.Module):
    def render(self,g,v,bg,k):
        return dict(images_pred=g.sin()+v.sum()+k.sum(),depths_pred=g.square())
    def render_feature_channels(self,g,m,v,k):
        return dict(images_pred=m.sin()+g.sum()+v.sum()+k.sum(),alphas_pred=m.square()+1)


class RenderCheckpoint(unittest.TestCase):
    def test_nested_render_outputs_and_gradients_match(self):
        native=Native();plain=Renderer(native,False);saved=Renderer(native,True)
        torch.manual_seed(5)
        g=torch.randn(1,4,requires_grad=True);m=torch.randn(1,4,requires_grad=True)
        view=torch.eye(4,requires_grad=True);k=torch.ones(4,requires_grad=True)
        def operation(renderer):
            rgb=renderer._run(lambda a,b,c:native.render(a,b,a.new_zeros(3),c),g,view,k)
            feature=renderer._features(dict(gaussians=g,membership=m),view,k)
            return sum(x.square().mean() for x in [*rgb.values(),*feature.values()])
        expected=operation(plain);grad=torch.autograd.grad(expected,(g,m,view,k))
        actual=operation(saved);got=torch.autograd.grad(actual,(g,m,view,k))
        torch.testing.assert_close(actual,expected)
        for a,b in zip(got,grad):torch.testing.assert_close(a,b)


if __name__=='__main__':unittest.main()
