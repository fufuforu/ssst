import unittest

import torch

from persistent_state import (
    PersistentObjectMemory,
    PersistentStateUpdater,
    blend_incremental_membership,
    one_to_one_state_matches,
)


class PersistentStateTests(unittest.TestCase):
    def test_matching_is_one_to_one(self):
        scores = torch.tensor([[.9, .2], [.8, .7]])
        accepted = torch.ones_like(scores, dtype=torch.bool)
        match = one_to_one_state_matches(scores, accepted)
        self.assertEqual(len(set(match.values())), len(match))
        self.assertEqual(match, {0: 0, 1: 1})

    def test_hidden_state_is_retained(self):
        memory = PersistentObjectMemory()
        q = torch.tensor([1., 0.])
        c = torch.tensor([0., 0., 1.])
        p = torch.tensor([.1, .9])
        memory.commit(7, q, c, p, .8, 0, True)
        memory.commit(7, torch.tensor([0., 1.]), c+1, p.flip(0), .9, 1, False)
        self.assertEqual(memory.states[7].last_seen, 0)
        self.assertTrue(torch.equal(memory.states[7].query, q))

    def test_membership_is_revisable_and_normalized(self):
        current = torch.tensor([[.4, .4], [.1, .7]])
        prior = torch.tensor([[.9, .0]])
        reliability = torch.tensor([[1., 0.]])
        result = blend_incremental_membership(current, [0], prior, reliability)
        self.assertTrue(torch.equal(result[:, 1], current[:, 1]))
        self.assertGreater(float(result[0, 0]), float(current[0, 0]))
        self.assertAlmostEqual(float(result[1, 0]), float(current[1, 0]), places=6)
        self.assertLess(float(result[0, 0]), 1.)

    def test_update_has_finite_gradients(self):
        module = PersistentStateUpdater(16, "P2")
        previous = torch.randn(3, 16, requires_grad=True)
        decoded = torch.randn(3, 16, requires_grad=True)
        spatial = torch.randn(3, 16, requires_grad=True)
        output = module(previous, decoded, spatial, torch.ones(3), torch.tensor([.2, .5, .9]))
        output.square().mean().backward()
        gradients = [p.grad for p in module.parameters() if p.requires_grad]
        self.assertTrue(all(g is None or torch.isfinite(g).all() for g in gradients))
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in gradients))


if __name__ == "__main__":
    unittest.main()
