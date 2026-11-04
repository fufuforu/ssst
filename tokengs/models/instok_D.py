"""InstTok numericfix generation with four RGB+K contexts and4096 anchors."""
import torch
from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted
from tokengs.models.input_types import ModelInputDecoder
from scripts.unposed_gt_protocol import gt_decoder

class InstTokD(AnchorQPInstTokAdapted):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.context_views=4
        assert self.opt.num_input_views==4 and self.core.reconstruction.opt.num_gs_tokens==4096
        self.architecture_name='QP_ANCHOR1_INSTOK_NUMERICFIX_D4096_CTX4_FT4_V1'

    def render_generated_gt(self,pred,batch):
        decoder=gt_decoder(batch);g=self.physical_gaussians(pred)
        rgb=self.metric_gs.render(g,decoder.cam_view,g.new_zeros(3),decoder.intrinsics);rgb['images_pred']=rgb['images_pred'].clamp(0,1)
        # NMS uses only the four generation contexts rendered at GT cameras.
        # Fixed Target6 may contain Novel frames in slots2/3, so never use them as contexts.
        generation_decoder=ModelInputDecoder(cam_view=batch['generation_cam_view_for_render_only'],intrinsics=batch['generation_intrinsics'])
        contexts=self.render_gt_features(pred,generation_decoder,context_views=4)
        features=self.render_gt_features(pred,decoder,context_views=2)
        features['instance_eligible']=contexts['instance_eligible'];features['instance_ranking_scores']=contexts['instance_ranking_scores']
        rgb.update(features);rgb.update(p_class=pred['p_class'],num_thing_queries=pred['num_thing_queries'])
        return rgb
