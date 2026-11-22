"""Child spatial evidence without child attention or changes to geometry/SH heads.

Pixel coordinates use pixel centers (x+.5,y+.5), transposed world-to-camera,
absolute pixel intrinsics, and native geometry/camera units throughout.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F

MODES = ('original', 'parent_projected', 'child_center')


def project(points, cam_view, intrinsics, image_hw, near=.06, far=60.):
    """Return align_corners=False grids [B,V,N,2] and finite/frustum mask.

    .06..60 native == .015..15 public == .1..100 meters for fresh4.
    No covariance is needed for center sampling; renderer lowpass is untouched.
    """
    h, w = image_hw
    with torch.autocast(points.device.type, enabled=False):
        p = points.float()
        cams = cam_view.float().transpose(-1, -2)
        xyz = torch.einsum('bvij,bnj->bvni', cams[..., :3, :3], p) + cams[..., None, :3, 3]
        z = xyz[..., 2]
        safe_z = torch.where(torch.isfinite(z) & (z > near), z, torch.ones_like(z))
        k = intrinsics.float()
        u = k[..., 0, None] * xyz[..., 0] / safe_z + k[..., 2, None]
        v = k[..., 1, None] * xyz[..., 1] / safe_z + k[..., 3, None]
        # Keep the entire bilinear kernel within the valid image support.
        valid = (torch.isfinite(xyz).all(-1) & torch.isfinite(u) & torch.isfinite(v)
                 & (z > near) & (z < far) & (u >= .5) & (u <= w-.5) & (v >= .5) & (v <= h-.5))
        grid = torch.stack((2*u/w-1, 2*v/h-1), -1)
        grid = torch.where(valid[..., None], grid, torch.zeros_like(grid))
    return grid, valid


def sample_views(maps, grid, valid, pixel_mask=None, chunk_size=8192, visibility=None):
    """Sample reduced maps [B,V,C,Hf,Wf]; aggregate only valid observations.

    Optional context-only visibility is a detached nonnegative [B,V,N] weight.
    Padding masks [B,V,1,H,W] require all bilinear contributors to be valid.
    Both-invalid returns has_evidence=False; caller must mask the *final* residual.
    """
    b, v, c, _, _ = maps.shape
    values, gates = [], []
    for start in range(0, grid.shape[2], chunk_size):
        g = grid[:, :, start:start+chunk_size]
        n = g.shape[2]
        s = F.grid_sample(maps.flatten(0, 1), g.reshape(b*v, n, 1, 2).to(maps.dtype),
                          mode='bilinear', padding_mode='border', align_corners=False)
        s = s.reshape(b, v, c, n).permute(0, 1, 3, 2)
        ok = valid[:, :, start:start+n] & torch.isfinite(s).all(-1)
        if pixel_mask is not None:
            m = F.grid_sample(pixel_mask.float().flatten(0, 1), g.reshape(b*v,n,1,2),
                              align_corners=False, padding_mode='zeros')
            ok = ok & (m.reshape(b,v,n) > 1-1e-6)
        weight = ok.float()
        if visibility is not None:
            vis = visibility[:, :, start:start+n].detach().float()
            weight = weight * torch.where(torch.isfinite(vis), vis.clamp_min(0), 0)
        # where instead of NaN*0; invalid evidence cannot contaminate any sample.
        s = torch.where(ok[...,None], s, torch.zeros_like(s))
        denominator = weight.sum(1)
        values.append((s.float()*weight[...,None]).sum(1)/denominator.clamp_min(1e-8)[...,None])
        gates.append(denominator > 0)
    return torch.cat(values, 1), torch.cat(gates, 1)


class GaussianConditionedAdapter(nn.Module):
    def __init__(self, width=2048, rank=64):
        super().__init__()
        self.reduce = nn.Linear(width, rank)
        self.hidden = nn.Sequential(nn.LayerNorm(rank), nn.Linear(rank, rank), nn.GELU())
        self.out = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, maps, positions, cameras, intrinsics, image_hw, head_weight,
                children, pixel_mask=None, visibility=None):
        b,v,c,h,w = maps.shape
        reduced = self.reduce(maps.permute(0,1,3,4,2)).permute(0,1,4,2,3).contiguous()
        grid, valid = project(positions.detach(), cameras.detach(), intrinsics.detach(), image_hw)
        sampled, gate = sample_views(reduced, grid, valid, pixel_mask, visibility=visibility)
        hidden = self.hidden(sampled.to(reduced.dtype))
        # Exact factorization: W_child @ (q_parent + out(hidden_child)).
        # Avoid materializing [B,65536,2048]; original Head parameters are reused.
        d = head_weight.shape[0] // children
        effective = torch.einsum('pcw,wr->pcr', head_weight.reshape(children,d,-1), self.out.weight)
        residual = torch.einsum('bnpr,pcr->bnpc', hidden.reshape(b,-1,children,hidden.shape[-1]), effective)
        residual = residual.flatten(1,2) * gate[...,None]
        self.last_stats = dict(valid_fraction=valid.float().mean().detach(),
                               no_evidence_fraction=(~gate).float().mean().detach())
        return residual


class AppearanceDecoder(nn.Module):
    """Exact native appearance path plus optional residual before original Head.

    Native has parent queries only. Child queries are conceptual broadcasts of
    the final parent state, with a low-rank child residual. No new attention.
    """
    def __init__(self, native, mode='original', rank=64):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'Unsupported mode {mode}; footprint is deliberately deferred')
        self.mode = mode
        self.color_dim = native.color_dim
        self.opt = copy.copy(native.opt)
        for name in ('post_rgb_decoder_blocks','post_rgb_delta_head','original_encoder_norm',
                     'original_kv_proj','original_k_proj_norm'):
            setattr(self, name, getattr(native, name))
        self.post_rgb_gs_tokens = native.post_rgb_gs_tokens
        # Retain exact activation implementations (including SH coefficient ordering).
        self._activate = type(native)._activate_post_output
        self.adapter = (None if mode == 'original' else
                        GaussianConditionedAdapter(self.opt.enc_embed_dim, rank))
        self.requires_grad_(True)

    def forward(self, context):
        required = {'geometry_tokens','partial','rgb_tokens','cameras','intrinsics','anchors'}
        if set(context) != required:
            raise ValueError('Appearance input is a strict Context-only schema')
        geometry = context['geometry_tokens'].detach()
        tokens = context['rgb_tokens'].detach()
        b,_,width = tokens.shape
        v = context['cameras'].shape[1]
        h,w = self.opt.img_size
        patch = self.opt.vggt_original_encoder_patch_size
        hf,wf = h//patch,w//patch
        if tokens.shape[1] != v*hf*wf:
            raise ValueError('RGB/Plucker patch grid layout differs')
        normalized = self.original_encoder_norm(tokens)
        kv = self.original_kv_proj(normalized).reshape(b,-1,2,self.opt.enc_num_heads,width//self.opt.enc_num_heads)
        keys, values = kv.permute(2,0,3,1,4).unbind(0)
        keys = self.original_k_proj_norm(keys)
        q = geometry
        if self.opt.vggt_original_encoder_post_use_color_tokens:
            q = q + self.post_rgb_gs_tokens[None].to(q.dtype)
        for layer in self.post_rgb_decoder_blocks:
            q = layer(q, keys, values)
        children = self.opt.num_gaussians_per_token
        raw = self.post_rgb_delta_head(q).reshape(b,-1,children,self.color_dim + 1).flatten(1,2)
        if self.adapter is not None:
            partial = context['partial'].detach()
            positions = partial[...,:3] if self.mode == 'child_center' else context['anchors'].detach().repeat_interleave(children,1)
            maps = tokens.reshape(b,v,hf,wf,width).permute(0,1,4,2,3)
            raw = raw + self.adapter(maps, positions, context['cameras'], context['intrinsics'],
                                     (h,w), self.post_rgb_delta_head.weight, children)
        color, opacity = self._activate(self, raw)
        partial = context['partial'].detach()
        position,scale,rotation = partial.split((3,3,4),-1)
        return torch.cat((position,opacity,scale,rotation,color),-1)


class FrozenGeometryReconstructor(nn.Module):
    """Single-pass integration; only this extraction may be cached in phase 1.

    Geometry is eval/no_grad, including RGB/Plucker patch embeddings. Appearance
    memory norm/KV, parent queries, six blocks, original Head, adapter train.
    """
    def __init__(self, native, mode='original', rank=64):
        super().__init__()
        native.eval().requires_grad_(False)
        self.native = native
        self.appearance = AppearanceDecoder(native, mode, rank)
        self.captured = {}
        self.handles = [native.original_encoder_norm.register_forward_pre_hook(self._tokens)]

    def _tokens(self, module, args):
        self.captured['rgb_tokens'] = args[0].detach()

    def _cameras(self, module, args, output):
        self.captured['cameras'],self.captured['intrinsics'] = output[1].detach(),output[2].detach()

    def train(self, mode=True):
        super().train(mode)
        self.native.eval()
        self.appearance.train(mode)
        return self

    @torch.no_grad()
    def extract(self, model_input):
        self.captured.clear()
        original = self.native.vggt_encoder.forward_with_cameras
        def capture(*args, **kwargs):
            output = original(*args, **kwargs)
            self._cameras(None, args, output)
            return output
        self.native.vggt_encoder.forward_with_cameras = capture
        try:
            latent = self.native.forward_encoder(model_input.encoder)
        finally:
            self.native.vggt_encoder.forward_with_cameras = original
        geo = self.native._forward_decoder_tokens(latent)
        partial = self.native._decode_partial_gaussians(geo)
        return dict(self.captured, geometry_tokens=geo.detach(), partial=partial.detach(),
                    anchors=self.native.anchor_final[0].detach())

    def forward(self, model_input):
        return self.appearance(self.extract(model_input))
