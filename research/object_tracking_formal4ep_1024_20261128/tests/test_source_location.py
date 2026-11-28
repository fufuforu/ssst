import unittest
import torch
from b2.source_location import install


class SourceLocationTests(unittest.TestCase):
    def test_registration_meta_and_autograd(self):
        install()
        # Operator source diagnostics must preserve working registration,
        # fake/meta dispatch and autograd, rather than replacing any kernels.
        lib=torch.library.Library('streaming_startup_regression','FRAGMENT')
        lib.define('double(Tensor x) -> Tensor')
        lib.impl('double',lambda x:x*2,'CompositeImplicitAutograd')
        x=torch.ones(3,requires_grad=True)
        torch.ops.streaming_startup_regression.double(x).sum().backward()
        self.assertTrue(torch.equal(x.grad,torch.full((3,),2.)))
        self.assertEqual(torch.ops.streaming_startup_regression.double(torch.empty(3,device='meta')).device.type,'meta')
        lib.define('identity(Tensor x) -> Tensor')
        @torch.library.register_fake('streaming_startup_regression::identity')
        def fake(x):return torch.empty_like(x)
        self.assertEqual(torch.ops.streaming_startup_regression.identity(torch.empty(2,device='meta')).shape,(2,))


if __name__=='__main__':unittest.main()
