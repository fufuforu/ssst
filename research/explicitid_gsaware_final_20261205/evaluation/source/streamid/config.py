from dataclasses import asdict, dataclass


@dataclass
class Config:
    id_association_mode: str = 'explicit_history_prototype'
    id_new_threshold: float = 0.18864953517913818  # fixed before this training; identical at final evaluation
    id_association_weight: float = 1.
    id_gate_weight: float = .5
    ome_mode: str = 'update'
    ome_dim: int = 256
    ome_gaussian_aware: bool = True
    ome_group_dim: int = 256
    ome_rope_pairs_per_axis: int = 42
    ome_rope_rho_ref: float = 4.5
    ome_median_iterations: int = 8
    ome_radius_floor: float = 1e-4
    understanding_memory: str = 'a2_sigmoid_many_to_one_causal'
    object_query_init: str = 'sam_geometry_superpoint_pool'
    object_superpoint_dim: int = 256
    geometry_source: str = 'depth_unprojected'
    isolate_understanding: bool = True
    tokens_per_frame: int = 1024
    anchor_sampling: str = 'fps'
    children: int = 16
    object_queries: int = 100
    feature_dim: int = 2048
    reconstruction_dim: int = 2048
    reconstruction_layers: int = 12
    reconstruction_heads: int = 16
    color_layers: int = 6
    rgb_patch_size: int = 16
    scale_cap: float = .075
    sh_rest_scale: float = .1
    context_views: int = 2
    novel_views: int = 2
    id_feature_dim: int = 256
    object_dim: int = 2048
    object_layers: int = 4
    object_heads: int = 16
    object_self_attention: bool = True
    id_slots: int = 256
    id_dim: int = 256
    id_layers: int = 6
    id_head_dim: int = 32
    id_relative_time_length: int = 4096
    backbone_size: int = 518
    image_size: int = 256
    checkpoint_blocks: bool = True
    no_object_weight: float = .1
    class_cost: float = 2.
    bce_cost: float = 5.
    dice_cost: float = 5.
    lambda_cls: float = .2
    lambda_mask: float = .5
    mask_bce_weight: float = 1.
    mask_dice_weight: float = 1.
    lambda_id: float = .1
    novel_mask_weight: float = 1.
    lpips_weight: float = .05
    ssim_weight: float = .2
    opacity_weight: float = .01
    confidence_threshold: float = .05
    id_threshold: float = .1
    mask_threshold: float = .5
    min_mask_pixels: int = 1
    support_purity: float = .5
    mask_nms_iou: float = .7
    alpha_threshold: float = .05
    global_mask_weight: float = 1.
    learning_rate: float = 1e-4
    weight_decay: float = .05
    epochs: int = 4
    def to_dict(self):
        return asdict(self)
