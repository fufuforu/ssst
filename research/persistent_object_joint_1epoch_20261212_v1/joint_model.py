"""Common full-gradient model; only arm C has the extra residual updater."""
import torch
from torch import nn
from ugo_model import GuidedModel
from streamid.persistent_state import PersistentObjectMemory,PersistentStateUpdater

class DirectUpdate(nn.Module):
    def __init__(self):
        super().__init__();self.variant='P1b';self.memory=PersistentObjectMemory();self.prior_control='valid'
    def clear(self):self.memory.clear()
    def forward(self,base,decoded,spatial,confidence,reliability):return base.float()

class JointModel(GuidedModel):
    def forward_frame(self,images):
        # Teacher freezes itself inside DistilledStreamVGGT; students and task
        # branches retain their full original training graphs here.
        geometry=self.backbone(images,streaming=True)
        reconstruction=self.reconstruction(geometry)
        persistent=getattr(self.objects,'persistent_state',None)
        objects=self.objects(geometry,reconstruction['anchor_source'].detach(),reconstruction['object_superpoint_clouds'],
            persistent_state=persistent,identity=self.identity,state_prior=None)
        return dict(geometry=geometry,**reconstruction,**objects)
    def train(self,mode=True):
        nn.Module.train(self,mode);self.backbone.teacher.eval();return self

def attach_arm(model,arm):
    if arm not in ('A','B','C'):raise ValueError(arm)
    model.arm=arm
    if arm=='A':model.objects.persistent_state=None
    elif arm=='B':model.objects.persistent_state=DirectUpdate()
    else:
        # Added module construction cannot perturb shared-core or data RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42);updater=PersistentStateUpdater(model.c.object_dim,'P1b')
        # Exactly the same initial q_base output as B, for clean paired control.
        nn.init.zeros_(updater.delta[-1].weight);nn.init.zeros_(updater.delta[-1].bias)
        model.objects.persistent_state=updater
    return model
