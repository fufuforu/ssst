import unittest
import torch
from capacity import dynamic_scopes
from b2.data import scopes


class CapacityProtocol(unittest.TestCase):
    def test_four_frames_matches_production(self):
        eligible=torch.tensor([True,False,True])
        for t in range(4):self.assertEqual(dynamic_scopes(t,eligible),scopes(t,eligible))
    def test_long_prefix_never_uses_future_context_or_target(self):
        for n in (1,2,8,16,32):
            eligible=torch.ones(n-1,dtype=torch.bool)
            for t in range(n):
                result=dynamic_scopes(t,eligible)
                self.assertEqual(result['current'],[t])
                self.assertEqual(result.get('history',[]),list(range(t)))
                self.assertEqual(result.get('novel',[]),list(range(n,n+t)))


if __name__=='__main__':unittest.main()
