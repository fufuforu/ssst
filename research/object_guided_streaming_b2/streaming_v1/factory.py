# SPDX-License-Identifier: Apache-2.0
"""Explicit A2 component reuse; original pipeline is used ONLY to load weights.

No original A2 generate/step/hook is called by the resulting streaming model.
"""
import json
import sys
from pathlib import Path
import torch
from torch import nn
from .config import Config
from .model import StreamingTokenScene3D
from .encoders import A2SingleFrameEncoder
from .rendering import A2Renderer

BASE=Path('/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/A2')
LOADER=Path('/space/mawb/tokenscene3d_streaming_a2_audit_20261125')
SHA='2eb83d98a12779bd763a99d632043f92f09c1d79c929cd8ad7211b90aba530fe'


class NativeKV(nn.Module):
    def __init__(self,native):
        super().__init__();self.encoder_norm=native.encoder_norm;self.kv_proj=native.kv_proj
        self.k_proj_norm=native.k_proj_norm;self.heads=native.opt.enc_num_heads
    def _encode_to_kv(self,context):return self(context)
    def forward(self,context):
        b,n,d=context.shape
        k,v=self.kv_proj(self.encoder_norm(context)).reshape(b,n,2,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        return self.k_proj_norm(k),v


class ColorKV(nn.Module):
    def __init__(self,native):
        super().__init__();self.norm=native.original_encoder_norm;self.proj=native.original_kv_proj
        self.k_norm=native.original_k_proj_norm;self.heads=native.opt.enc_num_heads
    def forward(self,context):
        b,n,d=context.shape
        k,v=self.proj(self.norm(context)).reshape(b,n,2,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        return self.k_norm(k),v


def build_a2(config=None,device='cuda',report_path=None):
    sys.path.insert(0,str(LOADER))
    from streaming_a2.load import load_a2
    baseline,baseline_cfg=load_a2(BASE,device=device)
    native=baseline.core.reconstruction;c=config or Config()
    # Original unposed wrapper installs a bound closure capturing the entire
    # offline baseline. The single-frame encoder never calls it; remove it so
    # keeping omega cannot retain the old billion-parameter decoder by accident.
    if 'forward' in baseline.frozen_omega.__dict__:del baseline.frozen_omega.__dict__['forward']
    if c.decoder_dim!=native.opt.enc_embed_dim or c.semantic_dim!=256 or c.visual_dim!=2048:
        raise ValueError('Production A2 feature spaces must match explicitly')
    c.scale_cap=native.non_rgb_activation_head.scale_cap
    c.sh_rest_scale=native.opt.gaussian_sh_rest_scale
    # Record object identity before moving modules; report exactly which source
    # parameters are retained and which newly initialized ones have no source.
    source={id(p):n for n,p in baseline.named_parameters()}
    encoder=A2SingleFrameEncoder(baseline.frozen_omega,baseline.sam_proposals,baseline.core.semantic_memory)
    model=StreamingTokenScene3D(encoder,A2Renderer(baseline.metric_gs),c).to(device)
    # Use four evenly spaced trained A2 reconstruction blocks, shared at every
    # timestep. This is an explicit lightweight-depth adaptation, not 12-layer parity.
    indices=[round(i*11/max(c.decoder_blocks-1,1)) for i in range(c.decoder_blocks)]
    if len(set(indices))!=len(indices):raise ValueError('Invalid native decoder layer mapping')
    # Baseline registered read hooks are not part of the new architecture.
    for block in native.enc_dec_backbone.decoder_blocks:
        block._forward_hooks.clear()
    model.decoder.blocks=nn.ModuleList([native.enc_dec_backbone.decoder_blocks[i] for i in indices])
    model.decoder.native_kv=NativeKV(native.enc_dec_backbone)
    model.decoder.native_color_kv=ColorKV(native)
    model.decoder.native_color_blocks=native.post_rgb_decoder_blocks
    # First baseline trains lightweight recurrent/conditioning/semantic modules
    # and output heads. Frozen native decoder blocks still backpropagate into
    # their latent inputs via activation checkpointing (no no_grad wrapper).
    model.decoder.blocks.requires_grad_(False)
    model.decoder.native_color_blocks.requires_grad_(False)
    model.decoder.native_kv.requires_grad_(False)
    model.decoder.native_color_kv.requires_grad_(False)
    model.decoder.anchor_content=native.anchor_content
    model.decoder.non_rgb=native.non_rgb_activation_head.deconv
    model.decoder.post=native.post_rgb_delta_head
    with torch.no_grad():
        model.decoder.slot.weight.copy_(native.gs_tokens)
        model.decoder.color_slot.weight.copy_(native.post_rgb_gs_tokens)
    panoptic=baseline.core.panoptic
    model.understanding.recon=nn.Sequential(baseline.core.native_to_baseline,panoptic.ln_h,panoptic.proj_h)
    model.understanding.class_ln=panoptic.class_ln;model.understanding.class_head=panoptic.class_head
    model.understanding.mask_head=baseline.core.semantic_memory.mask_embedder
    model.understanding.child_mlp=panoptic.child_mlp
    with torch.no_grad():model.understanding.child_index.weight.copy_(panoptic.child_index_embedding.weight[:16])
    # Loader returns an inference-frozen A2. Explicitly unfreeze the new task
    # network; retaining loader flags would silently freeze classifier/GS heads.
    model.requires_grad_(True)
    encoder.omega.requires_grad_(False);encoder.sam.requires_grad_(False)
    model.decoder.blocks.requires_grad_(False);model.decoder.native_color_blocks.requires_grad_(False)
    model.decoder.native_kv.requires_grad_(False);model.decoder.native_color_kv.requires_grad_(False)
    # Original object-layer weights transfer only where the exact operation and
    # shape agree. Query attention is restructured, so no implicit partial load.
    records=[];used=set()
    explicit={'decoder.slot.weight':'core.reconstruction.gs_tokens',
              'decoder.color_slot.weight':'core.reconstruction.post_rgb_gs_tokens',
              'understanding.child_index.weight':'core.panoptic.child_index_embedding.weight[:16]'}
    for name,p in model.named_parameters():
        origin=source.get(id(p),explicit.get(name))
        if origin:used.add(origin.split('[:')[0])
        records.append(dict(target=name,shape=list(p.shape),parameters=p.numel(),source=origin,
                            action='copied_or_reused' if origin else 'new',trainable=p.requires_grad))
    report=dict(baseline=str(BASE),checkpoint_sha256=SHA,decoder_layer_indices=indices,
        entries=records,excluded_source_parameters=sorted(set(source.values())-used),
        total_parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        frozen_modules=['encoder.omega','encoder.sam','decoder.blocks','decoder.native_color_blocks',
                        'decoder.native_kv','decoder.native_color_kv'],
        incompatible_loaded_parameters=[],strict_tensor_loading=True,
        caveats=['New recurrent/camera/object affinity weights require sequence training',
                 'A2 12 reconstruction blocks mapped to four shared native blocks',
                 'Native object attention is restructured; compatible classifier/mask/child modules reused'])
    model.parameter_sources=report
    if report_path:Path(report_path).write_text(json.dumps(report,indent=2)+'\n')
    # Leave only the modules owned by new model reachable. No old A2 generate.
    del baseline
    return model
