# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, asdict, field


@dataclass
class AdmissionConfig:
    neighbors: int = 8
    scale_min: float = .00015
    scale_max: float = .015
    distance_threshold: float = 2.0
    fully_covered_distance: float = 1.0
    opacity_min: float = .01
    contribution_min: float = 1e-5
    association_min: float = .55
    association_margin: float = .1
    token_novelty_threshold: float = .25
    token_peak_threshold: float = .8
    peak_contribution_fraction: float = .05
    new_object_threshold_multiplier: float = .6
    conservative_updates: int = 100
    conservative_threshold_multiplier: float = .5
    query_chunk: int = 8192


@dataclass
class Config:
    tokens_per_frame: int = 4096
    children: int = 16
    max_objects: int = 100
    dim: int = 256
    visual_dim: int = 2048
    decoder_dim: int = 2048
    semantic_dim: int = 256
    identity_dim: int = 64
    heads: int = 8
    recurrent_blocks: int = 4
    decoder_blocks: int = 12
    point_grid: int = 96
    max_points: int = 12288
    point_voxel: float = .002
    image_size: int = 256
    units_per_meter: float = .15
    scale_cap: float = .075
    sh_rest_scale: float = .1
    checkpoint_blocks: bool = True
    birth_threshold: float = .5
    candidate_class_min: float = .05
    match_probability: float = .15
    match_max_distance: float = .15
    duplicate_mask_iou: float = .7
    min_mask_pixels: int = 16
    association_chunk_tokens: int = 256
    object_visibility_mass: float = 1e-5
    learning_rate: float = 1e-4
    weight_decay: float = .05
    warmup_fraction: float = .05
    lr_floor: float = .1
    epochs: int = 4
    global_batch: int = 8
    solo_weight: float = 1.
    matching_weight: float = .1
    identity_weight: float = .05
    lpips_weight: float = .05
    depth_weight: float = .1
    pose_weight: float = .1
    understanding_weight: float = .1
    quick_val_interval: int = 100
    quick_val_windows: int = 16
    diagnostics_interval: int = 100
    max_adjacent_gap: int = 100
    max_sequence_span: int = 200
    target_overlap_min: float = .3
    overlap_depth_tolerance_m: float = .1
    admission: AdmissionConfig = field(default_factory=AdmissionConfig)

    def __post_init__(self):
        if isinstance(self.admission, dict):
            self.admission = AdmissionConfig(**self.admission)
        if self.children != 16:
            raise ValueError('B2 has exactly 16 children per reconstruction token')

    def to_dict(self):
        return asdict(self)
