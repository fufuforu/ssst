"""Exact baseline initialization, expanded color representation, official FoV RGB."""
import torch
from torch import nn
from tokengs.models.paper_baseline_ablation import PaperAblationModel
from tokengs.rendering.official_fov import OfficialFoVRenderer
from scripts.unposed_gt_protocol import NEAR_PUBLIC,FAR_PUBLIC

def expand_color_head(old,children=64):
    assert old.out_features==children*13 and old.bias is not None
    with torch.random.fork_rng(devices=[]):
        head=nn.Linear(old.in_features,children*76,device=old.weight.device,dtype=old.weight.dtype)
        with torch.no_grad():
            head.weight.zero_();head.bias.zero_()
            oldw=old.weight.reshape(children,13,old.in_features);oldb=old.bias.reshape(children,13)
            w=head.weight.reshape(children,76,old.in_features);b=head.bias.reshape(children,76)
            w[:,:12].copy_(oldw[:,:12]);b[:,:12].copy_(oldb[:,:12])
            w[:,75].copy_(oldw[:,12]);b[:,75].copy_(oldb[:,12])
    return head

class InstTokSHFoV(PaperAblationModel):
    def __init__(self,*args,adaptation_config,scene_scale_head=False,**kwargs):
        assert adaptation_config['ablation']=='full'
        super().__init__(*args,adaptation_config=adaptation_config,scene_scale_head=scene_scale_head,**kwargs)
        rec=self.core.reconstruction
        assert rec.opt.gaussian_sh_degree==1 and rec.opt.num_gs_tokens==1024
        rec.post_rgb_delta_head=expand_color_head(rec.post_rgb_delta_head)
        rec.color_dim=75;rec.post_output_dim=76;rec.opt=rec.opt.evolve(gaussian_sh_degree=4)
        self.metric_gs=OfficialFoVRenderer(self.opt.evolve(znear=NEAR_PUBLIC,zfar=FAR_PUBLIC))
        self.architecture_name='InstTok1024_SH4_officialFoV'

def verify_ablation_output(model,pred,step):
    from scripts.shfov_anchor_diagnostics import verify_anchor_output
    verify_anchor_output(model,pred,step)
    assert model.core.reconstruction.opt.gaussian_sh_degree==4
    assert pred['native_gaussians'].shape==(1,65536,86)
    audit=pred['ablation_audit'];assert audit['mode']=='full' and audit['gaussian_count']==65536 and 0<audit['query_count']<=512
    assert model.frozen_omega.source_identity['adaptation_updates']==3129
    return dict(status='PASSED',**audit,configured_SH=4,effective_SH=3,coefficients=25,active_coefficients=16,RGB_renderer='officialFoV')
