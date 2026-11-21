import math
import torch
from structexp.support import ChildSupport, rotation_matrix


def test_identity_disable_and_count():
    torch.manual_seed(3)
    tokens = torch.randn(1, 1024, 16)
    raw = torch.randn(1, 1024, 64, 3)
    for mode in ('B1', 'B2'):
        module = ChildSupport(16, 8, mode=mode,bound=7.3)
        torch.testing.assert_close(module(tokens, raw), raw, rtol=0, atol=0)
        module.enabled = False
        assert torch.equal(module(tokens, raw*100), raw*100)


def test_rotation_positive_finite_support_and_shared_state():
    module = ChildSupport(8, 4, bound=2.)
    with torch.no_grad():
        module.net[-1].weight.normal_(0, .3)
    tokens = torch.randn(2, 5, 8)
    raw = torch.randn(2, 5, 64, 3)*100
    out = module(tokens, raw)
    r, s = module.last['rotation'], module.last['scales']
    torch.testing.assert_close(r.transpose(-1, -2)@r, torch.eye(3).expand_as(r), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(torch.linalg.det(r), torch.ones(2, 5), atol=1e-6, rtol=1e-6)
    local = torch.einsum('bnji,bnpj->bnpi', r, out)/s[:, :, None]
    assert local.abs().max() <= 2.00001
    assert (s >= .25).all() and (s <= 4).all() and torch.isfinite(out).all()
    assert not torch.equal(s[:, 0], s[:, 1])
    # Identical children in a token share exactly the same transform.
    repeated = raw[:, :, :1].expand_as(raw)
    out = module(tokens, repeated)
    assert torch.equal(out, out[:, :, :1].expand_as(out))
    modified = tokens.clone(); modified[:, 0] += torch.randn(8)
    out2 = module(modified, repeated)
    assert torch.equal(out[:, 1:], out2[:, 1:])
    assert not torch.equal(out[:, 0], out2[:, 0])


def test_gradients_and_capacity_control():
    a, b = ChildSupport(16, 8, mode='B1'), ChildSupport(16, 8, mode='B2')
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    for module in (a, b):
        optimizer = torch.optim.Adam(module.parameters(), lr=.01)
        tokens, raw, target = torch.randn(1, 5, 16), torch.randn(1, 5, 64, 3), torch.randn(1, 5, 64, 3)
        start = None
        for step in range(12):
            optimizer.zero_grad(); loss = (module(tokens, raw)-target).square().mean()
            if start is None: start = float(loss.detach())
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
            if step == 3:
                assert (module.net[-1].weight.grad.norm(dim=1)>0).all()
                assert module.net[1].weight.grad.abs().sum()>0
            optimizer.step()
        assert float(loss.detach()) < start


def test_checkpoint_roundtrip_and_saturation():
    a = ChildSupport(8, 4)
    b = ChildSupport(8, 4); b.load_state_dict(a.state_dict(), strict=True)
    t, raw = torch.randn(1, 2, 8), torch.full((1, 2, 64, 3), 100., requires_grad=True)
    out = b(t, raw); out.sum().backward()
    assert out.abs().max() == b.bound
    assert raw.grad.abs().max() == 0  # There is no free unbounded bypass.
    extreme = rotation_matrix(torch.tensor([[1e6, -1e6, 0.]]))
    assert torch.isfinite(extreme).all()


def test_mixed_precision_and_installed_geometry_hook():
    from types import SimpleNamespace
    from torch import nn
    from structexp.support import install
    class Head(nn.Module):
        def __init__(self):
            super().__init__();self.deconv=nn.Linear(8,64*10)
        def forward(self,tokens):
            raw=self.deconv(tokens).reshape(tokens.shape[0],-1,10)
            return torch.cat((raw[...,:3],raw[...,3:6].exp(),torch.nn.functional.normalize(raw[...,6:],dim=-1)),-1)
    model=nn.Module();model.opt=SimpleNamespace(enc_embed_dim=8)
    model.non_rgb_activation_head=Head()
    install(model,'B2',bound=32.,rank=4)
    tokens=torch.randn(1,3,8);mu=torch.randn(1,3,3);radius=torch.rand(1,3)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        raw=model.non_rgb_activation_head.deconv(tokens).reshape(1,3,64,10)
        reference=torch.cat(((mu[:,:,None]+radius[:,:,None,None]*raw[...,:3].float()).flatten(1,2),model.non_rgb_activation_head(tokens)[...,3:].float()),-1)
        initial=model._decode_partial_gaussians_at(tokens,mu,radius)
        assert torch.equal(initial,reference)
        with torch.no_grad():model.child_support.net[-1].bias[3:]=torch.tensor([.4,-.2,.1])
        changed=model._decode_partial_gaussians_at(tokens,mu,radius)
        assert torch.equal(initial[...,3:],changed[...,3:])
        assert not torch.equal(initial[...,:3],changed[...,:3])
        changed[...,:3].square().mean().backward()
        assert model.child_support.net[-1].weight.grad.abs().sum()>0
        model.child_support.enabled=False
        assert torch.equal(model._decode_partial_gaussians_at(tokens,mu,radius),reference)
