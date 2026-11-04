from contextlib import contextmanager
import torch
from tokengs.models.qp_anchor_unposed_gt import AnchorQPUnposedGT
from tokengs.models.instok_metric_omega import FrozenMetricOmega

class AnchorQPInstTokAdapted(AnchorQPUnposedGT):
    def __init__(self,*args,adaptation_config,scene_scale_head=False,**kwargs):
        assert not scene_scale_head,'This single comparison arm does not add the scalar head'
        # Loading an adapted frozen asset must not advance the fresh native seed42 RNG.
        with torch.random.fork_rng(devices=[]):omega=FrozenMetricOmega(adaptation_config)
        super().__init__(*args,omega=omega,scene_scale_head=False,**kwargs)
        self.architecture_name='QP_ANCHOR1_INSTOK_PRE_ADAPTED_FROZEN_METRIC_V1'
    @contextmanager
    def context_inputs(self,rgb,intrinsics):
        if self.frozen_omega.context_K is not None:raise RuntimeError('Nested metric Context binding')
        self.frozen_omega.context_K=intrinsics.detach()
        try:
            with super().context_inputs(rgb,intrinsics):yield
        finally:self.frozen_omega.context_K=None
