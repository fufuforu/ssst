import torch
from torch import nn
from .reconstruction import Reconstruction
from .objects import Objects
from .identity import Identity,ObjectMemory,assign_words
from .rendering import global_channels


class Model(nn.Module):
    def __init__(self,c,backbone,renderer=None):
        super().__init__();self.c=c
        self.backbone=backbone;self.renderer=renderer
        self.reconstruction=Reconstruction(c);self.objects=Objects(c);self.identity=Identity(c)
        self.reset()

    def reset(self):
        self.backbone.reset()
        self.memory=ObjectMemory();self.scene_frames=[];self.time=0

    def forward(self,images,streaming=False):
        geometry=self.backbone(images,streaming=streaming)
        reconstruction=self.reconstruction(geometry)
        return dict(geometry=geometry,**reconstruction,**self.objects(geometry,reconstruction['anchor_source'].detach(),reconstruction['object_superpoint_clouds']))

    @torch.no_grad()
    def step(self,image):
        if self.training: raise RuntimeError('Free-running step requires eval mode')
        if image.ndim!=4 or image.shape[0]!=1: raise ValueError('One RGB frame only, [1,3,H,W]')
        if self.renderer is None: raise RuntimeError('Mask visibility filtering requires the real renderer')
        result=self(image[:,None],streaming=True);c=self.c
        features=result['object_tokens'][0]
        p=result['class_logits'][0,0].softmax(-1)
        confidence,classes=p.max(-1)
        gs=result['gaussians'][:,0];membership=result['gaussian_membership'][:,0]
        geometry=result['geometry'];k=geometry['intrinsics'].clone()
        k[...,:2,:]*=c.image_size/c.backbone_size
        render=self.renderer(gs,membership,geometry['c2w'],k)
        area=(render['masks'][0,0,:-1]>c.mask_threshold).flatten(1).sum(-1)
        active=(classes<20)&(confidence>=c.confidence_threshold)&(area>=c.min_mask_pixels)
        things=active&(classes>=2)
        logits=features.new_full((1,len(classes),c.id_slots+1),-1e4);logits[...,-1]=0
        if self.memory.features:
            history,ht,hi,hv=self.memory.tensors()
            times=torch.full((1,len(classes)),self.time,device=image.device,dtype=torch.long)
            logits=self.identity(features,times,things[None],history,ht,hi,hv)
        ids=torch.full_like(classes,-1)
        ids[things]=assign_words(logits[0,things],self.memory.used,c.id_slots,c.id_threshold)
        new_count=len(set(ids[things].tolist())-self.memory.used)
        # No-object and Stuff never enter ordinary identity memory.
        # Vote only among Thing classes for assigned instance IDs.
        class_distribution=p[:,:20].clone();class_distribution[:,:2]=0
        class_distribution/=class_distribution.sum(-1,keepdim=True).clamp_min(1e-8)
        self.memory.append(features[0],ids,things,class_distribution,confidence,self.time)
        channels=global_channels(membership[0],classes,ids,c.id_slots,active)[None]
        # Freeze each emitted frame; no old tokens/GS get decoded or updated again.
        frame=dict(gaussians=gs.detach().clone(),channels=channels.detach().clone(),
            tokens=result['tokens'][:,0].detach().clone(),ids=ids.detach().clone())
        self.scene_frames.append(frame);self.time+=1
        return dict(result,global_ids=ids,id_logits=logits,valid_queries=active,
            num_new_instances=new_count,num_active_global_ids=len(self.memory.used))

    def scene(self):
        if not self.scene_frames: raise ValueError('Scene is empty')
        return dict(gaussians=torch.cat([f['gaussians'] for f in self.scene_frames],1),
            channels=torch.cat([f['channels'] for f in self.scene_frames],1))
