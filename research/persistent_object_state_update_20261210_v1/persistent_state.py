"""Causal persistent object state and small, trainable observation updates."""
from dataclasses import dataclass

import torch
import os
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


@dataclass
class ObjectState:
    object_id: int
    query: torch.Tensor
    center: torch.Tensor
    class_probs: torch.Tensor
    confidence: float
    last_seen: int


class PersistentObjectMemory:
    def __init__(self):
        self.states = {}

    def clear(self):
        self.states.clear()

    def ordered(self, device):
        rows = [self.states[k] for k in sorted(self.states)]
        if not rows:
            return (), None, None
        return (
            tuple(x.object_id for x in rows),
            torch.stack([x.query for x in rows]).to(device),
            torch.stack([x.center for x in rows]).to(device),
        )

    def commit(self, object_id, query, center, class_probs, confidence, time, observed):
        if not observed:
            return
        q = query.detach().float().clone()
        c = center.detach().float().clone()
        p = class_probs.detach().float().clone()
        old = self.states.get(int(object_id))
        if old is not None:
            rate = max(.15, min(.65, float(confidence)))
            q = F.normalize((1-rate)*old.query.to(q.device) + rate*q, dim=-1)
            c = (1-rate)*old.center.to(c.device) + rate*c
            p = (1-rate)*old.class_probs.to(p.device) + rate*p
        self.states[int(object_id)] = ObjectState(
            int(object_id), q, c, p, float(confidence), int(time))


class PersistentStateUpdater(nn.Module):
    def __init__(self, dim, variant):
        super().__init__()
        if variant not in ("P1", "P2", "P3"):
            raise ValueError(variant)
        self.variant = variant
        hidden = 256
        self.state = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden))
        self.decoded = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden))
        self.spatial = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden))
        self.gate = nn.Sequential(nn.Linear(3*hidden + 2, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.delta = nn.Sequential(nn.Linear(3*hidden, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.norm = nn.LayerNorm(dim)
        nn.init.constant_(self.gate[-1].bias, -1.5)
        nn.init.normal_(self.delta[-1].weight, std=1e-3)
        nn.init.zeros_(self.delta[-1].bias)
        self.memory = PersistentObjectMemory()

    @torch.no_grad()
    def project_scene(self, records, geometry, ome, renderer, reconstruction, children, id_slots, image_size, backbone_size, radius_floor):
        if self.variant == "P1" or not records or not self.memory.states:
            return None
        from streamid.ome import decode_records

        scene = decode_records(reconstruction, records, children)
        k = geometry["intrinsics"].clone()
        k[..., :2, :] *= image_size / backbone_size
        rendered = renderer(scene["gaussians"], scene["channels"], geometry["c2w"], k)
        masks = rendered["masks"][0, 0, :id_slots].float()
        alpha = rendered["alpha"][0, 0, 0].float().clamp(0, 1)
        target_depth = F.interpolate(
            geometry["depth"][0, 0].permute(2, 0, 1)[None].float(),
            size=alpha.shape, mode="bilinear", align_corners=False)[0, 0]
        rendered_depth = rendered["depth"][0, 0, 0].float()
        rgb = F.interpolate(geometry["input_rgb"][0, 0][None].float(),
                            size=alpha.shape, mode="bilinear", align_corners=False)[0]
        color_error = (rendered["rgb"][0, 0].float() - rgb).abs().mean(0)
        confidence = F.interpolate(
            geometry["confidence"][0, 0][None, None].float(),
            size=alpha.shape, mode="bilinear", align_corners=False)[0, 0]
        confidence = confidence/(confidence+confidence.median().clamp_min(1e-6))
        valid = ((target_depth > 0) & (rendered_depth > 0)
                 & torch.isfinite(target_depth) & torch.isfinite(rendered_depth))
        depth_error = (target_depth.clamp_min(1e-5).log()
                       - rendered_depth.clamp_min(1e-5).log()).abs()
        reliability = alpha*torch.exp(-depth_error/.3)*torch.exp(-color_error/.3)*confidence
        reliability = torch.where(valid, reliability, torch.zeros_like(reliability))
        ids = tuple(sorted(self.memory.states))
        rows = torch.tensor(ids, device=masks.device, dtype=torch.long)
        if os.environ.get("POSU_SHUFFLE_SPATIAL") == "1" and len(ids) > 1:
            # Causal falsification control: preserve state vectors and compute,
            # permute only the mapping from persistent state to rendered mask.
            rows = rows.roll(1)
        soft = masks[rows]*reliability[None]
        visible = (soft > .05).flatten(1).sum(-1) >= 16
        object_confidence = []
        for i in range(len(ids)):
            weight = masks[rows[i]].clamp(0, 1)
            object_confidence.append((weight*reliability).sum()/weight.sum().clamp_min(1))
        return dict(ids=ids, masks=masks[rows], soft=soft, reliability=reliability,
                    visible=visible, object_confidence=torch.stack(object_confidence))

    def clear(self):
        self.memory.clear()

    def forward(self, previous, decoded, spatial, observation_confidence, prior_reliability):
        a = self.state(previous.float())
        b = self.decoded(decoded.float())
        z = self.spatial(spatial.float())
        aux = torch.stack((observation_confidence.float(), prior_reliability.float()), -1)
        gate = torch.sigmoid(self.gate(torch.cat((a, b, z, aux), -1)))
        if self.variant == "P1":
            gate = gate * observation_confidence.float().clamp(0, 1)[:, None]
        else:
            # Projection is a soft spatial prior; a weak or missing projection
            # reduces its influence while current observations can still update.
            gate = gate * (.25 + .75*prior_reliability.float().clamp(0, 1))[:, None]
        delta = self.delta(torch.cat((a, b, z), -1))
        return self.norm(previous.float() + gate*delta)


def one_to_one_state_matches(scores, accepted):
    """Maximum-score query/state matching with one query per persistent ID."""
    if scores.ndim != 2 or accepted.shape != scores.shape:
        raise ValueError("scores and accepted must be [current_queries, states]")
    if not scores.numel():
        return {}
    cost = -scores.detach().float().cpu().numpy()
    rows, cols = linear_sum_assignment(cost)
    return {int(r): int(c) for r, c in zip(rows, cols) if bool(accepted[r, c])}


def blend_incremental_membership(current, state_query_indices, prior, reliability):
    """Softly inherit visible prior ownership, preserving a valid mass simplex."""
    if current.ndim != 2 or prior.ndim != 2 or reliability.shape != prior.shape:
        raise ValueError("Expected current [anchors,queries], prior/reliability [states,anchors]")
    if prior.shape[1] != current.shape[0] or len(state_query_indices) != len(prior):
        raise ValueError("State and anchor dimensions disagree")
    mass = current.float().clone()
    for j, q in enumerate(state_query_indices):
        r = reliability[j].float().clamp(0, 1)
        # Keep the prior revisable: a conflicting current observation retains
        # at least half of the current prediction.
        gain = .5*r
        mass[:, q] = (1-gain)*mass[:, q] + gain*prior[j].float().clamp(0, 1)
    return mass
