import torch
from torch import nn
from streamid.config import Config
from streamid.model import Model
from streamid.backbone import camera_cached
from streamid.cameras import render_camera_gauge
from streamid.vendor.streamvggt.models.aggregator import Aggregator
from streamid.vendor.streamvggt.heads.camera_head import CameraHead
from streamid.vendor.streamvggt.heads.dpt_head import DPTHead
from streamid.metrics import SegmentationMetrics
from streamid.identity import ObjectMemory
from streamid.rendering import panoptic
import pytest

torch.set_num_threads(2)


def test_one_global_id_has_one_consensus_class():
    memory=ObjectMemory();memory.used={0,1}
    votes=torch.zeros(20);votes[2:8]=torch.tensor([.2,.19,.19,.19,.19,.04])
    other=torch.zeros(20);other[3]=1
    memory.class_votes={0:votes,1:other}
    masks=torch.zeros(1,5,1,2);masks[:,0]=.6;masks[:,1,:,0]=.4;masks[:,-1,:,1]=.4
    result=panoptic(masks,memory,slots=2,threshold=.5)
    assert result['instance'].unique().tolist()==[1]
    assert result['semantic'].unique().tolist()==[2]


def test_official_dense_heads_causal_and_cached():
    torch.manual_seed(22)
    agg=Aggregator(img_size=28,patch_size=14,embed_dim=32,depth=2,num_heads=4,patch_embed='conv').eval()
    camera=CameraHead(dim_in=64,trunk_depth=2,num_heads=4).eval()
    depth=DPTHead(64,output_dim=2,activation='exp',features=32,out_channels=[8,16,32,32],intermediate_layer_idx=[0,0,1,1]).eval()
    point=DPTHead(64,output_dim=4,activation='inv_log',features=32,out_channels=[8,16,32,32],intermediate_layer_idx=[0,0,1,1]).eval()
    images=torch.rand(1,4,3,28,28)
    with torch.no_grad():
        layers,start=agg(images)
        ref_depth=depth(layers,images=images,patch_start_idx=start)
        ref_points=point(layers,images=images,patch_start_idx=start)
        ref_camera=camera(layers)[-1]
        cache=[None]*2;cc=[[None]*2 for _ in range(4)]
        for t in range(4):
            values,s,cache=agg(images[:,t:t+1],past_key_values=cache,use_cache=True)
            pd=depth(values,images=images[:,t:t+1],patch_start_idx=s)
            pp=point(values,images=images[:,t:t+1],patch_start_idx=s)
            pc,cc=camera_cached(camera,values,cc)
            for x,y in zip(ref_depth,pd):torch.testing.assert_close(x[:,t:t+1],y,atol=3e-6,rtol=3e-6)
            for x,y in zip(ref_points,pp):torch.testing.assert_close(x[:,t:t+1],y,atol=3e-6,rtol=3e-6)
            torch.testing.assert_close(ref_camera[:,t:t+1],pc[-1],atol=3e-6,rtol=3e-6)
        altered=images.clone();altered[:,3]=1-images[:,3]
        changed,_=agg(altered)
        for head,ref in ((depth,ref_depth),(point,ref_points)):
            for x,y in zip(ref,head(changed,images=altered,patch_start_idx=start)):
                torch.testing.assert_close(x[:,:3],y[:,:3],atol=3e-6,rtol=3e-6)


def test_render_only_camera_gauge():
    gt=torch.eye(4).repeat(4,1,1);gt[:,0,3]=torch.arange(4).float()
    predicted=gt.clone();predicted[:,:3,3]=gt[:,:3,3]*3+torch.tensor([1.,2.,3.])
    render,report=render_camera_gauge(predicted,gt,gt)
    torch.testing.assert_close(render,predicted)
    assert report['scale']==3 and not report['uses_target_rgb']
    with pytest.raises(ValueError):render_camera_gauge(predicted[:1],gt[:1],gt)


def test_void_predictions_count_as_false_negatives():
    m=SegmentationMetrics()
    m.add(torch.full((4,4),255),torch.zeros(4,4,dtype=torch.long),torch.full((4,4),2),torch.ones(4,4,dtype=torch.long),{}, {})
    result=m.result()
    assert result['semantic_mIoU']==0 and result['panoptic_PQ']==0 and result['AP50']==0


class FixtureBackbone(nn.Module):
    """Structural lifecycle fixture, never a pretrained model substitute."""
    def reset(self):self.calls=0
    def forward(self,images,streaming=False):
        b,t=images.shape[:2];self.calls+=1
        device=images.device
        y,x=torch.meshgrid(torch.arange(8,device=device),torch.arange(8,device=device),indexing='ij')
        points=torch.stack((x/8,y/8,torch.ones_like(x)),-1).float()[None,None].expand(b,t,-1,-1,-1)
        return dict(points=points,confidence=torch.ones(b,t,8,8,device=device),rgb=images,
            features=[images.mean((2,3,4))[:,:,None,None].expand(b,t,4,32) for _ in range(4)],grid=(2,2),
            intrinsics=torch.eye(3,device=device)[None,None].expand(b,t,-1,-1),
            c2w=torch.eye(4,device=device)[None,None].expand(b,t,-1,-1))


class FixtureRenderer:
    def __call__(self,gs,features,c2w,k):
        # Deterministically make query zero visible for a state-transition test.
        b,n,q=features.shape;masks=features.new_zeros(b,1,q,8,8);masks[:,:,0]=1
        return dict(masks=masks)


def test_scene_accumulation_reset_and_immutable_history():
    c=Config(tokens_per_frame=8,object_queries=4,feature_dim=32,reconstruction_dim=32,reconstruction_layers=1,
        reconstruction_heads=4,object_dim=16,object_layers=1,object_heads=4,id_slots=64,id_dim=16,id_layers=2,
        id_head_dim=8,id_relative_time_length=4,confidence_threshold=.5,checkpoint_blocks=False,
        image_size=8,backbone_size=8)
    backbone=FixtureBackbone();model=Model(c,backbone,FixtureRenderer()).eval()
    with torch.no_grad():
        model.objects.classifier.weight.zero_();model.objects.classifier.bias.fill_(-10);model.objects.classifier.bias[2]=10
    first=None
    for t in range(16):
        output=model.step(torch.rand(1,3,8,8))
        if t==0:first=model.scene()['gaussians'].clone()
        if t+1 in (1,2,4,8,16):
            assert model.scene()['gaussians'].shape[1]==(t+1)*8*16
            assert backbone.calls==t+1
            torch.testing.assert_close(model.scene()['gaussians'][:,:8*16],first,rtol=0,atol=0)
    assert len(model.memory.features)==16
    model.reset()
    assert model.scene_frames==[] and model.memory.used==set() and backbone.calls==0
