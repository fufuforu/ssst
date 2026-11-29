"""Construct fresh A2 modules; task checkpoints are never loaded."""
import hashlib,json,os,sys
from pathlib import Path
import torch
from .config import Config
from .model import Model
from .decoder import Decoder
from .candidates import CandidateInitializer

BASE=Path('/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/A2')


def build(c=None,device='cuda',report=None):
    from .source_location import install as install_source_location
    install_source_location()
    import time
    started=time.monotonic()
    def stage(name):
        print(json.dumps(dict(event='model_initialization',stage=name,rank=os.getenv('RANK'),seconds=time.monotonic()-started)),flush=True)
    stage('runtime_imports')
    c=c or Config()
    cfg=json.loads((BASE/'B1/configuration.json').read_text())
    cfg.update(token_count=c.tokens_per_frame,children_per_token=c.children,
               num_gaussians=c.tokens_per_frame*c.children)
    os.environ['SP_BASE_CODE']=str(BASE/'model_code')
    sys.path.insert(0,str(BASE/'source'));sys.path.insert(0,str(BASE/'model_code'))
    from scripts.runtime_bootstrap import prepare_runtime
    prepare_runtime(BASE/'model_code')
    from .asset_verification import install as install_asset_verification
    install_asset_verification()
    from scripts.membership_geometry_sdpa import install as install_sdpa
    install_sdpa()
    from native_scannet.runtime import renderer
    renderer()
    from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted
    from tokengs.models.unified_superpoints import UnifiedQueryConfig
    from tokengs.options import config_defaults
    from sprecon.budget_variant import install,native_options
    from streaming_v1.encoders import A2SingleFrameEncoder
    from streaming_v1.factory import NativeKV,ColorKV
    from .rendering import Renderer
    opt=config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=6)
    pcfg=dict(cfg['config']);pcfg.update(point_grid=c.point_grid,max_points=c.max_points,point_voxel=c.point_voxel)
    # No load_a2/task_state/checkpoint_final_live: only frozen official Omega,
    # verified preadaptation and SAM assets are loaded by this constructor.
    torch.manual_seed(42)
    stage('construct_backbone_and_load_assets')
    baseline=AnchorQPInstTokAdapted(opt,config=UnifiedQueryConfig(**pcfg),scene_scale_head=False,
                                  adaptation_config=cfg,native_options=native_options(cfg))
    stage('backbone_assets_loaded')
    install(baseline,cfg)
    native=baseline.core.reconstruction
    assert native.sp_initializer.budget==c.tokens_per_frame
    assert native.gs_tokens.shape[0]==native.post_rgb_gs_tokens.shape[0]==c.tokens_per_frame
    if 'forward' in baseline.frozen_omega.__dict__:del baseline.frozen_omega.__dict__['forward']
    encoder=A2SingleFrameEncoder(baseline.frozen_omega,baseline.sam_proposals,baseline.core.semantic_memory)
    initializer=CandidateInitializer(c,native.sp_initializer,native.anchor_visual)
    # Hook captures baseline native object; own initialization uses the explicit
    # projection addition instead, avoiding a retained duplicate model graph.
    native.anchor_visual._forward_hooks.clear()
    decoder=Decoder(c,native,NativeKV(native.enc_dec_backbone),ColorKV(native))
    model=Model(c,encoder,Renderer(baseline.metric_gs,c.checkpoint_rendering),initializer,decoder)
    del baseline,native
    model.requires_grad_(True)
    model.encoder.omega.requires_grad_(False).eval();model.encoder.sam.requires_grad_(False).eval()
    model=model.to(device)
    stage('model_on_device')
    records=[]
    for name,p in model.named_parameters():
        origin='fresh_seed42'
        if name.startswith('encoder.omega.'):
            origin='verified_official_Omega_plus_preadaptation3129'
        elif name.startswith('encoder.sam.'):
            origin='pretrained_SAM'
        records.append(dict(name=name,shape=list(p.shape),trainable=p.requires_grad,origin=origin))
    value=dict(parameters=records,config=c.to_dict(),
               trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
               frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad),
               backbone_identity=model.encoder.omega.source_identity,
               task_checkpoint_loaded=False,decoder_layers=len(model.decoder.blocks),
               color_layers=len(model.decoder.color_blocks))
    if report:Path(report).write_text(json.dumps(value,indent=2)+'\n')
    return model
