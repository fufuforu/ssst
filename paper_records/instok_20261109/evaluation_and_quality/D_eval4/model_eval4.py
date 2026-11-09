"""Evaluation-only view-count adapter; source model files and parameters stay intact."""
from contextlib import contextmanager


def build_model(arm,opt,training,config):
    from native_scannet.core import options as native_options
    if arm=='fresh4':
        from tokengs.models.instok_train4_eval2 import InstTokTrain4Eval2
        from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted
        from tokengs.models.qp_anchor_unposed_gt import AnchorQPUnposedGT

        class EvalFour(InstTokTrain4Eval2):
            @contextmanager
            def context_inputs(self,rgb,intrinsics):
                assert not self.training and rgb.shape[1]==4 and self.context_views==4
                # The source method hardcodes eval=2. Retain the same inherited
                # RGB+K binding but bind all four registered contexts in eval.
                with AnchorQPInstTokAdapted.context_inputs(self,rgb,intrinsics):
                    yield

            def render_gt_features(self,pred,decoder,context_views=None):
                return AnchorQPUnposedGT.render_gt_features(self,pred,decoder,
                    context_views=4 if context_views is None else context_views)

        cls=EvalFour
    else:
        from tokengs.models.instok_D import InstTokD
        cls=InstTokD
    return cls(opt,native_options=native_options().evolve(num_input_views=4,num_gs_tokens=4096),
        config=config,scene_scale_head=False,adaptation_config=training)
