"""Shared bounded support for child centers; no changes to child GS shapes."""
import math
import torch
from torch import nn


def rotation_matrix(angles):
    """Bounded Euler coordinates, exact SO(3), identity at zero."""
    x, y, z = (math.pi * torch.tanh(angles)).unbind(-1)
    cx, cy, cz = x.cos(), y.cos(), z.cos()
    sx, sy, sz = x.sin(), y.sin(), z.sin()
    return torch.stack((cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx,
                        sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx,
                        -sy, cy*sx, cy*cx), -1).reshape(*x.shape, 3, 3)


class ChildSupport(nn.Module):
    def __init__(self, width=2048, rank=64, children=64, mode='B2', bound=32.):
        super().__init__()
        if mode not in ('B1', 'B2') or bound <= 0:
            raise ValueError('invalid support configuration')
        self.mode, self.enabled = mode, True
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, rank),
                                 nn.GELU(), nn.Linear(rank, 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('bound', torch.tensor(float(bound)))
        # Six independent child-dependent residual fields, every output is active.
        j = torch.arange(children).float()[:, None, None] + .5
        k = torch.arange(1, 7).float()[None, None, :]
        axis = torch.arange(3).float()[None, :, None]
        self.register_buffer('basis', torch.sin(j*k*.37+axis*1.17)/math.sqrt(6))
        self.last = {}

    def forward(self, tokens, raw):
        if not self.enabled:
            return raw.float()
        with torch.autocast(raw.device.type, enabled=False):
            state = self.net(tokens.float()).float()
            raw = raw.float()
            if self.mode == 'B1':
                delta = torch.einsum('bnk,jck->bnjc', state, self.basis)
                return raw + delta
            rotation = rotation_matrix(state[..., :3])
            scales = torch.exp(math.log(4)*torch.tanh(state[..., 3:]))
            local = torch.einsum('bnji,bnpj->bnpi', rotation, raw)
            # Equivalent to C*clip(local/C), avoiding identity roundoff for
            # non-power-of-two calibrated C.
            bounded = local.clamp(-self.bound, self.bound)
            result = torch.einsum('bnij,bnpj->bnpi', rotation,
                                  bounded*scales[:, :, None])
            self.last = dict(rotation=rotation.detach(), scales=scales.detach(),
                             clip_fraction=(local.abs()>self.bound).float().mean().detach(),
                             raw=raw.detach(), local=local.detach(), centers=result.detach())
            return result


def install(native, mode, bound=32., rank=64):
    """Install after strict baseline load; retain all old state_dict names.

    Uses the audited AnchoredQuerySplat hook, so post appearance still consumes
    the live geometry token. Turning enabled=False restores its original XYZ.
    """
    import types
    if mode == 'B0':
        return native
    native.child_support = ChildSupport(native.opt.enc_embed_dim, rank, 64, mode, bound)

    def decode(self, tokens, mu, radius):
        raw = self.non_rgb_activation_head.deconv(tokens).reshape(*tokens.shape[:2], 64, 10)
        activated = self.non_rgb_activation_head(tokens)
        offset = self.child_support(tokens, raw[..., :3])
        pos = mu[:, :, None, :]+radius[:, :, None, None]*offset
        return torch.cat((pos.flatten(1, 2), activated[..., 3:].float()), -1)

    native._decode_partial_gaussians_at = types.MethodType(decode, native)
    return native
