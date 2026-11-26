# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, asdict


@dataclass
class Config:
    tokens_per_frame: int = 1024
    max_spatial_tokens: int = 4096
    gaussians_per_token: int = 16
    max_object_queries: int = 100
    recurrent_dim: int = 256
    visual_dim: int = 2048
    decoder_dim: int = 2048
    semantic_dim: int = 256
    identity_dim: int = 64
    heads: int = 8
    recurrent_blocks: int = 4
    decoder_blocks: int = 4
    patch_grid: int = 32
    image_size: int = 256
    units_per_meter: float = .15
    scale_cap: float = .075
    sh_rest_scale: float = .1
    checkpoint_blocks: bool = True
    context_views: int = 4
    target_views: int = 4
    epochs: int = 4
    birth_threshold: float = .5

    def __post_init__(self):
        if self.gaussians_per_token!=16:raise ValueError('V1 requires 16 GS per token')
        if not 0<self.tokens_per_frame<=self.patch_grid**2:raise ValueError('Candidate budget exceeds distinct patch sites')
        if self.max_spatial_tokens<self.tokens_per_frame:raise ValueError('Invalid scene capacity')
        if any(d%self.heads for d in (self.recurrent_dim,self.decoder_dim,self.semantic_dim)):
            raise ValueError('Attention widths must divide heads')

    def to_dict(self):return asdict(self)
