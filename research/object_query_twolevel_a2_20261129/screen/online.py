"""RGB+known-K streaming inference. GT never enters the generation API."""
import torch
from torch import nn
from .native import Provider


class OnlineScene(nn.Module):
    def __init__(self,baseline,joint_model):
        super().__init__();self.baseline=baseline;self.model=joint_model;self.provider=Provider(baseline,semantic_features=joint_model.query.variant!='v4')
        assert joint_model.reconstruction.decoder.native is baseline.core.reconstruction
        self.eval()

    @torch.no_grad()
    def step(self,image,k,state=None):
        previous=None if state is None else state['frontend']
        observation=self.provider.observe(image,k,
            None if previous is None else previous['image'],
            None if previous is None else previous['k'],
            None if previous is None else previous['camera'])
        frame={key:observation[key] for key in ['camera','k','depth','pointmap','semantic','masks','mask_scores']}
        frame['native_observation']=observation
        with torch.autocast(image.device.type,dtype=torch.bfloat16,enabled=image.is_cuda):
            output,scene=self.model.step(frame,None if state is None else state['scene'])
        # Scene memory holds tokens/anchors/queries, not persistent GS. One RGB
        # frame is separately retained for the causal A2 two-view frontend.
        assert 'gs_parts' not in scene and 'decoded_parts' not in scene
        return output,dict(scene=scene,frontend=dict(image=image.detach(),k=k.detach(),camera=observation['camera'].detach()))

    @torch.no_grad()
    def render(self,pred,camera,k):
        view=torch.linalg.inv(camera).transpose(-1,-2);gs=pred['gaussians']
        rgb=self.model.reconstruction.renderer.render(gs,view,gs.new_zeros(3),k)
        maps=self.model.query.render(pred,camera,k)
        return dict(rgb,**maps)
