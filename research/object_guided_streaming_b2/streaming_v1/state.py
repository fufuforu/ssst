# SPDX-License-Identifier: Apache-2.0
"""Latent-only state; variable-length batches use masks and never render padding."""
from dataclasses import dataclass, fields
import torch


class TensorState:
    def map(self,fn):
        return type(self)(**{f.name:(getattr(self,f.name).map(fn) if isinstance(getattr(self,f.name),TensorState)
                         else fn(getattr(self,f.name)) if torch.is_tensor(getattr(self,f.name)) else getattr(self,f.name)) for f in fields(self)})
    def to(self,*args,**kwargs):return self.map(lambda x:x.to(*args,**kwargs))
    def detach(self):return self.map(lambda x:x.detach())
    def clone(self):return self.map(lambda x:x.clone())


@dataclass
class SpatialState(TensorState):
    latent_tokens: torch.Tensor
    token_ids: torch.Tensor
    anchor_centers: torch.Tensor
    anchor_radii: torch.Tensor
    appearance_features: torch.Tensor
    valid_mask: torch.Tensor
    creation_step: torch.Tensor


@dataclass
class SemanticState(TensorState):
    semantic_tokens: torch.Tensor
    semantic_confidence: torch.Tensor
    semantic_validity: torch.Tensor


@dataclass
class ObjectState(TensorState):
    object_queries: torch.Tensor
    object_ids: torch.Tensor
    identity_embeddings: torch.Tensor
    object_confidence: torch.Tensor
    active_mask: torch.Tensor
    centers: torch.Tensor
    scales: torch.Tensor


@dataclass
class CameraState(TensorState):
    c2w: torch.Tensor
    scene_scale: torch.Tensor
    frame_index: torch.Tensor


@dataclass
class SceneState(TensorState):
    spatial: SpatialState
    semantic: SemanticState
    objects: ObjectState
    camera: CameraState

    def save(self,path):torch.save(self.detach().to('cpu'),path)
    @staticmethod
    def load(path,device='cpu'):
        state=torch.load(path,map_location=device,weights_only=False)
        if not isinstance(state,SceneState):raise ValueError('Invalid state checkpoint')
        return state


def batch_states(states):
    """Spatial padding is explicit; fixed object slots and camera fields concatenate."""
    if not states:raise ValueError('Empty batch')
    m=max(s.spatial.latent_tokens.shape[1] for s in states)
    def combine(items):
        cls=type(items[0]);out={}
        for f in fields(items[0]):
            values=[getattr(x,f.name) for x in items]
            if isinstance(values[0],TensorState):out[f.name]=combine(values)
            else:
                if cls in (SpatialState,SemanticState):
                    padded=[]
                    for v in values:
                        shape=(1,m,*v.shape[2:]);p=v.new_zeros(shape);p[:,:v.shape[1]]=v;padded.append(p)
                    values=padded
                out[f.name]=torch.cat(values,0)
        return cls(**out)
    return combine(states)


def unbatch_states(state):
    result=[]
    for b in range(state.spatial.valid_mask.shape[0]):
        mask=state.spatial.valid_mask[b]
        def one(value):return value[b:b+1]
        item=state.map(one)
        for sub in (item.spatial,item.semantic):
            for f in fields(sub):setattr(sub,f.name,getattr(sub,f.name)[:,mask])
        result.append(item)
    return result
