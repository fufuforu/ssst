"""Official causal aggregator and heads, with an explicit persistent cache API.

No task network or target camera enters this module. Coordinates retain the
official common scene gauge. There is no per-frame scale normalization.
"""
import hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from .anchors import unproject
from .vendor.streamvggt.models.aggregator import Aggregator
from .vendor.streamvggt.heads.camera_head import CameraHead, modulate
from .vendor.streamvggt.heads.dpt_head import DPTHead
from .vendor.streamvggt.heads.head_act import activate_pose
from .vendor.streamvggt.utils.pose_enc import pose_encoding_to_extri_intri



def depth_world_points(depth, k, c2w):
    # The caller may be under BF16 training autocast. Keep geometry in FP32.
    with torch.autocast(depth.device.type, enabled=False):
        return unproject(depth.float().permute(0,1,4,2,3), k.float(), c2w.float())


def anchor_projection_diagnostic(geometry, anchors, source, render_size=256):
    with torch.no_grad(), torch.autocast(anchors.device.type, enabled=False):
        w2c=torch.linalg.inv(geometry['c2w'].float())
        camera=torch.einsum('btij,btnj->btni',w2c[...,:3,:3],anchors.float())+w2c[...,:3,3][:,:,None]
        pixel=torch.einsum('btij,btnj->btni',geometry['intrinsics'].float(),camera)
        pixel=pixel[...,:2]/pixel[...,2:].clamp_min(1e-8)
        height,width=geometry['points'].shape[2:4]
        expected=torch.stack((source%width+.5,source//width+.5),-1)
        error=(pixel-expected).norm(dim=-1)*(render_size/width)
        return dict(max_error_pixels=float(error.max()),median_error_pixels=float(error.median()),
                    positive_depth_fraction=float((camera[...,2]>0).float().mean()),
                    geometry_dtype=str(geometry['points'].dtype),geometry_source='depth_unprojected')


def camera_cached(head, layers, caches, iterations=4):
    """Keep independent KV histories for each refinement and each trunk block.

    Upstream shares the trunk cache across refinements. That accumulates four
    entries per frame and differs from its own parallel forward. This adapter
    changes cache indexing only, with the original parameters/operations.
    """
    pose_tokens = head.token_norm(layers[-1][:, :, 0])
    b, s, _ = pose_tokens.shape
    if s != 1:
        raise ValueError('Cached CameraHead accepts exactly one frame')
    pred = None
    outputs = []
    for iteration in range(iterations):
        prior = head.empty_pose_tokens.expand(b, s, -1) if pred is None else pred.detach()
        shift, scale, gate = head.poseLN_modulation(head.embed_pose(prior)).chunk(3, -1)
        tokens = pose_tokens + gate * modulate(head.adaln_norm(pose_tokens), shift, scale)
        for block_index, block in enumerate(head.trunk):
            tokens, caches[iteration][block_index] = block(
                tokens, past_key_values=caches[iteration][block_index], use_cache=True)
        delta = head.pose_branch(head.trunk_norm(tokens))
        pred = delta if pred is None else pred.detach() + delta
        outputs.append(activate_pose(pred, trans_act=head.trans_act,
            quat_act=head.quat_act, fl_act=head.fl_act))
    return outputs, caches


class FrozenStreamVGGT(nn.Module):
    taps = (4, 11, 17, 23)

    def __init__(self, checkpoint, expected_sha256, size=518, use_amp=False, point_source='depth_unprojected'):
        super().__init__()
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Official StreamVGGT weight missing: {checkpoint}')
        digest = hashlib.sha256()
        with checkpoint.open('rb') as f:
            for chunk in iter(lambda: f.read(16*1024**2), b''):
                digest.update(chunk)
        if not expected_sha256 or digest.hexdigest() != expected_sha256:
            raise ValueError('Pin the verified official weight SHA256 before loading')
        self.aggregator = Aggregator()
        self.camera_head = CameraHead()
        self.point_head = DPTHead(dim_in=2048, output_dim=4, activation='inv_log', conf_activation='expp1')
        self.depth_head = DPTHead(dim_in=2048, output_dim=2, activation='exp', conf_activation='expp1')
        if checkpoint.suffix == '.safetensors':
            from safetensors.torch import load_file
            state = load_file(str(checkpoint))
        else:
            state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
            state = state.get('model', state)
        # Tracking head is unrelated to reconstruction; everything else must load strictly.
        state = {k:v for k,v in state.items() if not k.startswith('track_head.')}
        self.load_state_dict(state, strict=True)
        if point_source not in ('point_head', 'depth_unprojected'): raise ValueError(point_source)
        self.point_source = point_source
        self.size = size
        self.use_amp = use_amp
        if size % 14:
            raise ValueError('StreamVGGT input must be divisible by patch size 14')
        self.weight_sha256 = digest.hexdigest()
        self.requires_grad_(False).eval()
        self.reset()

    def train(self, mode=True):
        super().train(False)
        return self

    def reset(self):
        self.frame_index = 0
        self.aggregator_cache = [None] * self.aggregator.depth
        self.camera_cache = [[None] * self.camera_head.trunk_depth for _ in range(4)]

    def cache_bytes(self):
        def size(x):
            if torch.is_tensor(x): return x.numel()*x.element_size()
            return sum(size(y) for y in x) if isinstance(x, (tuple, list)) else 0
        return size(self.aggregator_cache) + size(self.camera_cache)

    @torch.no_grad()
    def forward(self, images, streaming=False):
        # Keep the same attention implementation for rectangular cached and
        # square parallel attention. Automatic dispatch otherwise changes
        # kernels across the two modes. FP32 roundoff is still measured by
        # the consistency gate; this does not imply bitwise equality.
        with sdpa_kernel(SDPBackend.MATH):
            return self._forward(images, streaming)

    def _forward(self, images, streaming=False):
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError('Expected [B,T,3,H,W] RGB only')
        b, t = images.shape[:2]
        if streaming and (b != 1 or t != 1):
            raise ValueError('Official special-token cache slicing only supports B=T=1')
        rgb = F.interpolate(images.flatten(0,1), (self.size,self.size),
            mode='bilinear', align_corners=False, antialias=True).reshape(b,t,3,self.size,self.size)
        with torch.autocast(rgb.device.type, dtype=torch.bfloat16, enabled=rgb.is_cuda and self.use_amp):
            if streaming:
                layers, start, self.aggregator_cache = self.aggregator(rgb,
                    past_key_values=self.aggregator_cache, use_cache=True, past_frame_idx=self.frame_index)
            else:
                layers, start = self.aggregator(rgb)
        # Official prediction heads run in FP32. DPT only mixes within each frame.
        layers = [x.float() for x in layers]
        with torch.autocast(rgb.device.type, enabled=False):
            if streaming:
                poses, self.camera_cache = camera_cached(self.camera_head, layers, self.camera_cache)
                self.frame_index += 1
            else:
                poses = self.camera_head(layers)
            depth, depth_conf = self.depth_head(layers, images=rgb, patch_start_idx=start)
            with torch.no_grad():
                points, confidence = self.point_head(layers, images=rgb, patch_start_idx=start)
            extrinsics, k = pose_encoding_to_extri_intri(poses[-1], (self.size,self.size))
        homogeneous = torch.eye(4, device=rgb.device).expand(b,t,4,4).clone()
        homogeneous[:,:,:3,:] = extrinsics
        c2w=torch.linalg.inv(homogeneous)
        if self.point_source == 'depth_unprojected':
            points=depth_world_points(depth,k,c2w)
        # Keep original point-head confidence/FPS policy for a controlled XYZ-only change.
        return dict(features=[layers[i][:,:,start:] for i in self.taps],
            points=points, confidence=confidence, depth=depth, depth_confidence=depth_conf,
            camera=poses[-1], camera_iterations=torch.stack(poses,dim=2), c2w=c2w, intrinsics=k,
            grid=(self.size//14,self.size//14), rgb=rgb, input_rgb=images,
            native_layers=layers, patch_start_idx=start)
