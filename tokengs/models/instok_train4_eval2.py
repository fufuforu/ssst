"""Fresh seed42 native model:4096tokens; four training/two evaluation RGB+K views."""
from contextlib import contextmanager
import torch
from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted
from native_scannet.core import options as native_options
from scripts.view24_support import expanded_tensor,TOKEN_TABLES

class InstTokTrain4Eval2(AnchorQPInstTokAdapted):
    def __init__(self,*args,adaptation_config,**kwargs):
        opt=args[0];assert opt.num_input_views in (2,4)
        # Construct the original1024 model before expanding tokens: changing table size
        # must not shift initialization RNG for all subsequent native/understanding tensors.
        kwargs['native_options']=native_options().evolve(num_input_views=opt.num_input_views,num_gs_tokens=1024)
        super().__init__(*args,adaptation_config=adaptation_config,**kwargs)
        rec=self.core.reconstruction
        with torch.no_grad():
            for path in TOKEN_TABLES:
                name=path.rsplit('.',1)[1];old=getattr(rec,name)
                setattr(rec,name,torch.nn.Parameter(expanded_tensor(path,old.detach(),4096)))
        rec.opt=rec.opt.evolve(num_gs_tokens=4096)
        self.context_views=opt.num_input_views
        self.supervision_context_views=adaptation_config['understanding_supervised_views']
        self.architecture_name='QP_ANCHOR1_INSTOK_4096_TRAIN4_EVAL2_FRESH4_V1'

    @contextmanager
    def context_inputs(self,rgb,intrinsics):
        expected=4 if self.training else 2
        if rgb.shape[1]!=expected:raise ValueError(f'Expected{expected} RGB+K contexts in this mode')
        previous=self.context_views;self.context_views=expected
        try:
            with super().context_inputs(rgb,intrinsics):yield
        finally:self.context_views=previous

    def render_gt_features(self,pred,decoder,context_views=None):
        n=self.supervision_context_views if self.training else 2
        return super().render_gt_features(pred,decoder,context_views=n if context_views is None else context_views)
