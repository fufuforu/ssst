"""Load the exact D4096 architecture, evaluate only original two contexts."""
from tokengs.models.instok_D import InstTokD
from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted

class InstTokDEval2(InstTokD):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.context_views=2

    def generate_unposed(self,rgb,intrinsics):
        assert not self.training and rgb.shape[1]==intrinsics.shape[1]==2
        return super().generate_unposed(rgb,intrinsics)

    def render_generated_gt(self,pred,batch):
        assert not self.training and self.context_views==2
        assert batch['generation_frame_ids'].shape[1]==2
        # Base render uses only original Context2 for mask NMS, renders fixed6.
        return AnchorQPInstTokAdapted.render_generated_gt(self,pred,batch)
