# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
import torch
from streaming_v1.state import SpatialState, SemanticState, ObjectState, TensorState


@dataclass
class State(TensorState):
    spatial: SpatialState
    semantic: SemanticState
    objects: ObjectState
    camera: torch.Tensor
    step: int
    next_token_id: int
    parent_ids: torch.Tensor
    association: torch.Tensor

    def to(self, device):
        return State(self.spatial.to(device),self.semantic.to(device),self.objects.to(device),
                     self.camera.to(device),self.step,self.next_token_id,
                     self.parent_ids.to(device),self.association.to(device))

    def save(self,path):
        torch.save(self.detach().to('cpu'),path)

    @staticmethod
    def load(path,device='cpu'):
        value=torch.load(path,map_location='cpu',weights_only=False)
        if not isinstance(value,State):raise ValueError('Not a B2 persistent state')
        return value.to(device)


def select_spatial(spatial, index):
    return SpatialState(*(getattr(spatial,k)[:,index] for k in spatial.__dataclass_fields__))


def concatenate(first, second):
    return SpatialState(*(torch.cat((getattr(first,k),getattr(second,k)),1)
                          for k in first.__dataclass_fields__))
