import unittest
import torch


class AdjointContext(unittest.TestCase):
    def test_no_grad_allows_local_renderer_adjoint_without_state_graph(self):
        with torch.no_grad():
            feature=torch.tensor([2.])
            with torch.enable_grad():
                dummy=torch.zeros(1,requires_grad=True)
                lifted=torch.autograd.grad(dummy*3,dummy,grad_outputs=feature,create_graph=False)[0]
            state=lifted+feature
            self.assertFalse(state.requires_grad)
            torch.testing.assert_close(state,torch.tensor([8.]))


if __name__=='__main__':unittest.main()
