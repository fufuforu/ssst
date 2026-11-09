"""Six controlled interventions around the exact InstTok adapted epoch4 baseline."""
from pathlib import Path
import types
import torch
from torch import nn
from torch.nn import functional as F
from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted
from tokengs.models.qp_anchor_unposed_gt import AnchorQPUnposedGT
from tokengs.models.qp_anchor_joint4 import AnchorBaselineCore,READ_LAYERS,scale_gaussians,native_row
from tokengs.models.instok_metric_omega import MetricOmega
from tokengs.models.superpoint_dual_core import superpoint_scene_normalization
from tokengs.models.object_locus_panoptic_v1_lift import lift_features
from tokengs.models.input_types import ModelInputDecoder
from tokengs.models.object_locus_posefree_geometry import camera_vectors
from native_scannet.anchor_geometry import AnchoredQuerySplat
from native_scannet.core import model_input,native

MODES=('full','no_preadaptation','no_geometric_anchor','no_superpoint_query','anchor_membership','no_semantic_lifting','no_local_descriptor')

class OfficialFrozenMetricOmega(MetricOmega):
    def __init__(self,cfg):
        super().__init__(cfg['options']['vggt_checkpoint'])
        self.source_identity.update(adaptation_updates=0,adapted_checkpoint=None,adapted_sha256=None)
        self.requires_grad_(False);self.eval()
    def train(self,mode=True):return super().train(False)
    @torch.no_grad()
    def forward(self,rgb):return super().forward(rgb)

class NativeUnanchored(AnchoredQuerySplat):
    def _forward_decoder_tokens(self,latent):
        batch=len(self.anchor_seed['mu'])
        tokens=self.get_gs_tokens(batch)
        assert latent.eye_token is not None
        tokens=torch.cat((latent.eye_token[:,None].to(tokens.dtype),tokens),1)
        mu=tokens.new_zeros((batch,self.opt.num_gs_tokens,3)).float()
        radius=tokens.new_ones((batch,self.opt.num_gs_tokens)).float()
        self.anchor_reads={};self.anchor_update_norms=[];self.anchor_bias_shape=None
        for i,block in enumerate(self.enc_dec_backbone.decoder_blocks):
            tokens=block(tokens,latent.keys,latent.values,attn_bias=None)
            if i+1 in READ_LAYERS:self.anchor_reads[i+1]=(mu,radius)
        self.anchor_final=(mu,radius)
        return tokens[:,1:]
    def _decode_partial_gaussians_at(self,tokens,mu,radius):
        # Restore native absolute XYZ activation, as well as native scale/rotation.
        return native.QuerySplat._decode_partial_gaussians(self,tokens).float()

def construct_mask_features(core,final,semantic_g,grid,memory):
    mode=core.ablation
    # Preserve the baseline operation order when its paths are enabled.
    if mode!='no_semantic_lifting':
        evidence,gate,_=lift_features(grid,semantic_g,memory['decoder'],memory['renderer'])
    if mode=='no_local_descriptor':
        child=final['f_anchor'].repeat_interleave(64,1)
    else:
        child,_=core.panoptic.gaussian_child_features(final['anchor_embedding'],final['f_anchor'],semantic_g,final['mu'],final['radii'])
    if mode=='no_semantic_lifting':
        features=child+.1*core.panoptic.W_res(child).tanh()
    else:
        features=gate*evidence+(1-gate)*child+.1*core.panoptic.W_res(child).tanh()
    return features

def membership_logits(core,features,queries):
    if core.ablation=='anchor_membership':
        b,g,d=features.shape;assert g%64==0
        pooled=features.reshape(b,g//64,64,d).mean(2)
        logits=(pooled@core.semantic_memory.mask_embedder(queries).transpose(1,2)).repeat_interleave(64,1)
    else:logits=features@core.semantic_memory.mask_embedder(queries).transpose(1,2)
    return logits

def learned_query_initialization(under,table,cloud):
    n=under['query'].shape[1];assert n<=table.shape[0]
    # Retain query count and support assignments for an initialization-only comparison.
    # No scene-specific superpoint feature, center or radius initializes the queries.
    center=cloud['origin'].reshape(1,1,3).expand(1,n,3)
    radius=cloud['scale'].reshape(1,1).expand(1,n)
    return dict(under,query=table[:n][None],centers=center,radii=radius)

class AblationCore(AnchorBaselineCore):
    def prepare_memory(self,omega,rgb,renderer):
        if self.ablation!='no_geometric_anchor':return super().prepare_memory(omega,rgb,renderer)
        # No FPS/scene anchor seed is generated or read in this arm.
        mu=rgb.new_zeros((1,1024,3));radius=rgb.new_ones((1,1024))
        return dict(fm=self.semantic_memory(omega['patch_layers'],rgb),renderer=renderer,
            decoder=ModelInputDecoder(cam_view=torch.linalg.inv(omega['c2w']).transpose(-1,-2),intrinsics=camera_vectors(omega['k'])),
            native=native_row(omega,rgb),anchor_seed=dict(mu=mu,radius=radius,indices=torch.arange(1024,device=rgb.device)[None]))

    def forward(self,cloud,memory,superpoint_ids=None):
        if superpoint_ids is not None:cloud=dict(cloud,point_superpoint_ids=superpoint_ids)
        under=self.initializer.understanding(cloud)
        fm=memory['fm'];row=memory['native'];self.read_states={};self.capture=True
        self.reconstruction.vggt_encoder.row=row
        self.reconstruction.anchor_seed=memory['anchor_seed']
        try:
            with torch.autocast(row['rgb'].device.type,dtype=torch.bfloat16,enabled=self.training and row['rgb'].is_cuda):
                g_native=self.reconstruction.forward_gaussians(model_input(row)).float()
        finally:self.capture=False;self.reconstruction.vggt_encoder.row=None
        reads=self.read_states;self.read_states={}
        if set(reads)!=set(READ_LAYERS):raise ValueError('Native semantic read states missing')
        g=scale_gaussians(g_native,.25)
        image=F.interpolate(fm.flatten(0,1),size=(32,32),mode='bilinear',align_corners=False)
        image=image.reshape(1,2,256,1024).permute(0,1,3,2).reshape(1,2048,256)
        q=c=s=ell=None;states=[]
        for layer in READ_LAYERS:
            raw=reads[layer]
            anchor_mu,anchor_radius=self.reconstruction.anchor_reads[layer]
            with torch.no_grad(),torch.autocast(raw.device.type,dtype=torch.bfloat16,enabled=self.training and raw.is_cuda):
                partial=self.reconstruction._decode_partial_gaussians_at(raw,anchor_mu,anchor_radius).float()
                mu=partial[...,:3].reshape(1,-1,64,3).mean(2)*.25
                radii=partial[...,3:6].reshape(1,-1,64,3).mean((2,3)).clamp_min(1e-4)*.25
            h=self.native_to_baseline(raw)
            if layer==6:
                origin,ell=superpoint_scene_normalization(mu)
                stuff=self.panoptic.stuff_ln(fm.mean((1,3,4))[:,None]+self.panoptic.stuff_seed[None])
                q=torch.cat((under['query'],stuff),1)
                c=under['centers'];s=under['radii'][...,None].expand(-1,-1,3)
            a=self.panoptic.encode_token(h,mu,radii,ell)
            f=self.panoptic.ln_mask_a(self.panoptic.W_mask_a(a))
            semantic=self.panoptic.layers[f'L{layer}'](h,a,mu,q,c,s,ell,image,self.semantic_memory.mask_embedder,f,0)
            q,c,s=semantic['q'],semantic['c'],semantic['s']
            state=dict(semantic,layer=layer,tokens=h,mu=mu,radii=radii,scene_origin=origin)
            states.append(state)
        final=states[-1];n=under['query'].shape[1]
        # All LU geometry paths, including feature lift and mask rasterization,
        # use detached GS. No semantic module feeds native generation.
        semantic_g=g.detach()
        grid=F.interpolate(fm.flatten(0,1),size=(256,256),mode='bilinear',align_corners=False).reshape(1,2,256,256,256)
        features=construct_mask_features(self,final,semantic_g,grid,memory)
        logits=membership_logits(self,features,q)
        if self.ablation=='anchor_membership':
            assert torch.equal(logits.reshape(1,1024,64,-1),logits.reshape(1,1024,64,-1)[:,:,:1].expand(-1,-1,64,-1))
        classification=self.panoptic.classify(q);final.update(classification)
        count=self.reconstruction.opt.num_gs_tokens
        parent=torch.arange(count,device=g.device).repeat_interleave(64)
        return dict(states=states,gaussians=g,native_gaussians=g_native,gaussian_membership=logits.sigmoid(),gaussian_mask_logits=logits,
            thing_logits19=classification['thing_logits19'],p_class=classification['p_class'],q_pre=under['query'],
            unified_query=q[:,:n],superpoints=under,cloud=cloud,pred_iou=None,gaussian_parent_anchor=parent,
            gaussian_parent_query=parent,gaussian_parent_query_semantics='legacy_alias_of_anchor_index_not_object_query',
            num_thing_queries=n,num_superpoint_queries=n,num_object_queries=n,num_stuff_queries=2,
            num_reconstruction_anchors=count,num_gaussians=g.shape[1],
            initial_anchor_mu=memory['anchor_seed']['mu']*.25,initial_anchor_radius=memory['anchor_seed']['radius']*.25,anchor_point_indices=memory['anchor_seed']['indices'][0])

class PaperAblationModel(AnchorQPInstTokAdapted):
    def __init__(self,*args,adaptation_config,scene_scale_head=False,**kwargs):
        mode=adaptation_config['ablation'];assert mode in MODES
        if mode=='no_preadaptation':
            with torch.random.fork_rng(devices=[]):omega=OfficialFrozenMetricOmega(adaptation_config)
            AnchorQPUnposedGT.__init__(self,*args,omega=omega,scene_scale_head=False,**kwargs)
        else:super().__init__(*args,adaptation_config=adaptation_config,scene_scale_head=scene_scale_head,**kwargs)
        self.ablation=mode;self.core.__class__=AblationCore;self.core.ablation=mode
        self.architecture_name='InstTok_baseline4_controlled_ablation_'+mode
        if mode=='no_geometric_anchor':
            self.core.reconstruction.__class__=NativeUnanchored
            self.core.reconstruction.anchor_content.requires_grad_(False)
            self.core.reconstruction.anchor_visual.requires_grad_(False)
        if mode=='no_superpoint_query':
            with torch.random.fork_rng(devices=[]):
                table=nn.Parameter(torch.empty(self.config.max_superpoints,self.config.dim))
                nn.init.normal_(table,std=.02)
            self.core.register_parameter('ablation_free_queries',table)
            initializer=self.core.initializer.understanding
            original=initializer.forward
            def free_queries(cloud,*args,**kwargs):
                return learned_query_initialization(original(cloud,*args,**kwargs),self.core.ablation_free_queries,cloud)
            initializer.forward=free_queries
            initializer.requires_grad_(False);self.gfm_projection.requires_grad_(False)
        if mode=='no_local_descriptor':
            self.core.panoptic.child_mlp.requires_grad_(False)
            self.core.panoptic.child_index_embedding.requires_grad_(False)

    def generate_unposed(self,*args,**kwargs):
        pred=super().generate_unposed(*args,**kwargs)
        pred['ablation_audit']=dict(mode=self.ablation,geometry_preadaptation=self.ablation!='no_preadaptation',geometric_anchoring=self.ablation!='no_geometric_anchor',superpoint_query_initialization=self.ablation!='no_superpoint_query',semantic_lifting=self.ablation!='no_semantic_lifting',local_child_descriptor=self.ablation!='no_local_descriptor',anchor_level_membership=self.ablation=='anchor_membership',token_count=1024,gaussian_count=pred['num_gaussians'],query_count=pred['num_thing_queries'],source_support_matching_preserved=True,gradient_isolation_preserved=True)
        return pred

def verify_ablation_output(model,pred,step):
    if model.ablation!='no_geometric_anchor':
        from scripts.qp_anchor_diagnostics import verify_anchor_output
        verify_anchor_output(model,pred,step)
    else:
        assert type(model.core.reconstruction) is NativeUnanchored
        g=pred['native_gaussians']
        assert g.shape==(1,65536,23) and torch.isfinite(g).all() and (g[...,4:7]>0).all()
        assert len(model.core.reconstruction.anchor_reads)==4
    audit=pred['ablation_audit']
    assert audit['mode']==model.ablation and audit['token_count']==1024 and audit['gaussian_count']==65536
    assert 0<audit['query_count']<=512
    if model.ablation=='no_preadaptation':
        assert model.frozen_omega.source_identity['adaptation_updates']==0 and model.frozen_omega.source_identity['adapted_checkpoint'] is None
    else:assert model.frozen_omega.source_identity['adaptation_updates']==3129
    if model.ablation=='anchor_membership':
        m=pred['gaussian_membership'].reshape(1,1024,64,-1)
        assert torch.equal(m,m[:,:,:1].expand_as(m))
    return dict(status='PASSED',**audit)
