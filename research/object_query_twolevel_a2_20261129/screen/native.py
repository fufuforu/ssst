import json,sys,os
from pathlib import Path
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
A2=Path('/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/A2')


def bootstrap():
    from b2.source_location import install
    install()
    for p in [A2/'source',A2/'model_code']:
        if str(p) not in sys.path:sys.path.insert(0,str(p))
    os.environ['SP_BASE_CODE']=str(A2/'model_code')
    from scripts.runtime_bootstrap import prepare_runtime
    prepare_runtime(A2/'model_code')
    from native_scannet.runtime import renderer
    renderer()
    from b2.asset_verification import cached_sha
    from scripts import verified_runtime_stage
    verified_runtime_stage.sha=lambda p:cached_sha(p,ROOT/'asset_verification')
    from scripts.membership_geometry_sdpa import install as sdpa
    sdpa()


def load_a2(device='cuda'):
    bootstrap()
    from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted
    from tokengs.models.unified_superpoints import UnifiedQueryConfig
    from tokengs.options import config_defaults
    from sprecon.budget_variant import install,native_options
    from scripts.native_joint4_support import task_state
    from b2.asset_verification import cached_sha
    cfg=json.loads((A2/'B1/configuration.json').read_text())
    source=A2/'B1/train/checkpoint_final_live.pt'
    digest=cached_sha(source,ROOT/'asset_verification')
    saved=torch.load(source,map_location='cpu',mmap=True,weights_only=False)
    assert saved['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    cfg.update(token_count=1024,children_per_token=16,num_gaussians=16384)
    pcfg=dict(saved['meta']['config']);pcfg.update(point_grid=96,max_points=12288,point_voxel=.002)
    opt=config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=7)
    torch.manual_seed(42)
    model=AnchorQPInstTokAdapted(opt,config=UnifiedQueryConfig(**pcfg),scene_scale_head=False,
        adaptation_config=cfg,native_options=native_options(cfg))
    install(model,cfg)
    target=task_state(model);assert target.keys()==saved['model'].keys(),(target.keys()-saved['model'].keys(),saved['model'].keys()-target.keys())
    with torch.no_grad():
        for name,tensor in target.items():
            weight=saved['model'][name]
            if name in ['core.reconstruction.gs_tokens','core.reconstruction.post_rgb_gs_tokens']:
                assert weight.shape==(4096,2048);weight=weight[:1024]
            assert tensor.shape==weight.shape,name
            tensor.copy_(weight)
    del saved
    model.requires_grad_(False).eval().to(device)
    native=model.core.reconstruction
    assert native.gs_tokens.shape==native.post_rgb_gs_tokens.shape==(1024,2048)
    assert len(native.enc_dec_backbone.decoder_blocks)==12 and len(native.post_rgb_decoder_blocks)==6
    assert native.opt.num_gaussians_per_token==16 and native.sp_initializer.budget==1024
    for block in native.enc_dec_backbone.decoder_blocks:block._forward_hooks.clear()
    return model,dict(source=str(source),sha256=digest,full_updates=4172,loaded_task_tensors=len(target),
        slot_conversion='first 1024 trained slots from 4096; children16 unchanged',native_blocks=12,color_blocks=6,
        reconstruction_parameters=sum(p.numel() for p in native.parameters()),
        frozen_VGGT_parameters=sum(p.numel() for p in model.frozen_omega.parameters()),
        frozen_2D_semantic_parameters=sum(p.numel() for p in model.core.semantic_memory.parameters()),
        frozen=True,GT_generation_inputs=False)


def scale_gs(g,s=.25):
    return torch.cat((g[...,:3]*s,g[...,3:4],g[...,4:7]*s,g[...,7:]),-1)


class Provider:
    """Causal previous/current RGB pair; first frame repeats its own RGB only.

    Frozen VGGT pair poses compose into the first-frame scene coordinate frame.
    Candidate allocation uses CURRENT-view support only. GT is not an argument.
    """
    def __init__(self,baseline,semantic_features=True):
        self.semantic_features=semantic_features
        self.baseline=baseline;self.native=baseline.core.reconstruction;self.native_parity_verified=False

    @torch.no_grad()
    def observe(self,image,k,previous=None,previous_k=None,previous_camera=None):
        from tokengs.models.unified_superpoints import lift_context_cloud
        from tokengs.models.qp_anchor_joint4 import native_row
        from streaming_v1.encoders import sam_fp32
        pair=torch.stack((image if previous is None else previous,image),1)
        keys=torch.stack((k if previous_k is None else previous_k,k),1)
        with self.baseline.context_inputs(pair,keys):omega=self.baseline.frozen_omega(pair)
        base=torch.eye(4,device=image.device)[None] if previous_camera is None else previous_camera
        omega=dict(omega,c2w=base[:,None]@omega['c2w'])
        omega['points']=torch.einsum('bij,bvhwj->bvhwi',base[:,:3,:3],omega['points'])+base[:,None,None,None,:3,3]
        view=0 if previous is None else 1
        camera=omega['c2w'][:,view]
        semantic=self.baseline.core.semantic_memory(omega['patch_layers'],pair)[:,view] if self.semantic_features else None
        proposals=sam_fp32(self.baseline.sam_proposals,image[:,None])[0][0]
        cur={key:omega[key][:,view:view+1] for key in ['points','depth','confidence']}
        cur['patch_layers']=[x[:,view:view+1] for x in omega['patch_layers']]
        from tokengs.models.gfm_dual_stream_components import gfm_grid
        raw=gfm_grid(cur['patch_layers'])
        grid=self.baseline.gfm_projection(raw.permute(0,1,3,4,2)).permute(0,1,4,2,3).contiguous()
        cloud=lift_context_cloud(cur,grid,image[:,None],self.baseline.config,[proposals])
        if len(cloud['points'])<1024:raise ValueError('Current-view cloud has fewer than1024 unique points; no repeated anchors allowed')
        seed=self.native.sp_initializer(cloud,dict(rgb=image[:,None],omega=cur))
        row=native_row(omega,pair)
        return dict(seed=seed,cloud=cloud,seed_input=dict(rgb=image[:,None],omega=cur),row=row,semantic=semantic,masks=torch.stack([torch.as_tensor(p['mask'],device=image.device,dtype=torch.bool) for p in proposals]) if proposals else torch.empty(0,256,256,device=image.device,dtype=torch.bool),
            mask_scores=[float(p.get('score',1.)) for p in proposals],pointmap=cur['points'][:,0],
            camera=camera,k=k,depth=cur['depth'][:,0])

    def latent(self,observation):
        from native_scannet.core import model_input
        native=self.native;native.vggt_encoder.row=observation['row']
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                return native.forward_encoder(model_input(observation['row']).encoder)
        finally:native.vggt_encoder.row=None

    @torch.no_grad()
    def candidate(self,observation):
        latent=self.latent(observation);self.native.anchor_seed=observation['seed']
        captured=[]
        handle=self.native.enc_dec_backbone.decoder_blocks[-1].register_forward_hook(lambda m,a,o:captured.append(o[:,1:]))
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16):g=self.native.forward_decoder(latent).float()
        finally:handle.remove()
        seed=observation['seed'];decoded=captured[0].float()
        if not self.native_parity_verified:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                restored,restored_tokens,_=SceneDecoder(self.native)(latent,seed)
            torch.testing.assert_close(restored,scale_gs(g),rtol=1e-4,atol=1e-5)
            torch.testing.assert_close(restored_tokens.float(),decoded,rtol=1e-4,atol=1e-5)
            self.native_parity_verified=True
        anchor_latent=decoded
        return dict(gs=scale_gs(g),decoded=decoded,anchor_latent=anchor_latent,
            centers=seed['mu']*.25,radii=seed['radius'][...,None]*.25,
            colors=seed['color'])


class SceneDecoder(nn.Module):
    """A2 native2048 decoder, RGB+ray ColorKV, all historical tokens retained.

    The first decode is the native A2 query construction. On subsequent frames
    old 2048D decoder tokens propagate as queries beside 1024 new anchor queries.
    No256D compression, camera head, appearance GRU or admission is introduced.
    """
    def __init__(self,native):super().__init__();self.native=native
    def forward(self,latent,seed,previous=None):
        n=self.native
        mu=seed['mu'];radius=seed['radius'];color=seed['color']
        if previous is not None:
            mu=torch.cat((previous['mu'],mu),1);radius=torch.cat((previous['radius'],radius),1);color=torch.cat((previous['color'],color),1)
        origin=mu.mean(1,keepdim=True);ell=(mu-origin).square().sum(-1).mean(-1).sqrt().clamp_min(.2)
        content=torch.cat(((mu-origin)/ell[:,None,None],(radius/ell[:,None])[...,None],color),-1)
        n.anchor_seed=seed # The trained SP-projection forward hook reads this seed.
        new=n.gs_tokens[None]+n.anchor_content(content[:,-1024:])+n.anchor_visual(seed['visual'])
        queries=new if previous is None else torch.cat((previous['tokens'],new),1)
        token=torch.cat((latent.eye_token[:,None].to(queries.dtype),queries),1)
        for block in n.enc_dec_backbone.decoder_blocks:token=block(token,latent.keys,latent.values)
        token=token[:,1:]
        partial=n._decode_partial_gaussians_at(token,mu,radius).float()
        slots=n.post_rgb_gs_tokens.repeat(token.shape[1]//1024,1)
        rgb=token+slots[None]
        for block in n.post_rgb_decoder_blocks:rgb=block(rgb,latent.post_rgb_keys,latent.post_rgb_values)
        values=n._post_output(rgb);sh,alpha=n._activate_post_output(values)
        gs=scale_gs(torch.cat((partial[...,:3],alpha,partial[...,3:],sh),-1).float())
        return gs,token,dict(tokens=token,mu=mu,radius=radius,color=color)


class LiveReconstruction(nn.Module):
    def __init__(self,baseline,variant='b2'):
        super().__init__();self.variant=variant;self.decoder=SceneDecoder(baseline.core.reconstruction)
        self.renderer=baseline.metric_gs
    def step(self,frame,previous):
        from streaming_v1.rendering import A2Renderer
        from native_scannet.core import model_input
        observation=frame['native_observation'];n=self.decoder.native
        with torch.autocast('cuda',enabled=False):
            seed=n.sp_initializer(observation['cloud'],observation['seed_input'])
        n.vggt_encoder.row=observation['row']
        try:latent=n.forward_encoder(model_input(observation['row']).encoder)
        finally:n.vggt_encoder.row=None
        gs,decoded,state=self.decoder(latent,seed,previous)
        with torch.no_grad():
            anchor_latent=decoded.detach().float()
            renderer=A2Renderer(self.renderer)
            features=observation['semantic'] if self.variant!='v4' else gs.new_ones(1,1,256,256)
            ce,cm=renderer.lift(features,gs[:,-16384:].detach(),observation['camera'],observation['k'])
            if previous is None:fe,fm=ce,cm
            else:fe,fm=renderer.lift(features,gs.detach(),observation['camera'],observation['k'])
        f=dict(frame,proposal_cloud=observation['cloud'],gs=gs[:,-16384:],decoded=decoded[:,-1024:],anchor_latent=anchor_latent[:,-1024:],
            centers=seed['mu']*.25,radii=seed['radius'][...,None]*.25,
            candidate_evidence=ce,candidate_mass=cm,
            full_evidence=fe,full_mass=fm)
        if self.variant=='v4':
            for key in ['candidate_evidence','full_evidence','semantic','proposal_cloud','masks','mask_scores']:f.pop(key,None)
        n.anchor_seed=None # Current observation is not persistent scene memory.
        return f,gs,decoded,anchor_latent,state
