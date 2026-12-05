"""A differentiable CPU fixture checks the joint loss plumbing, not CUDA quality."""
import torch
from torch import nn
from streamid.config import Config
from streamid.model import Model
from streamid.training import step
from streamid.rendering import add_void_background


class Backbone(nn.Module):
    def reset(self):self.time=0
    def cache_bytes(self):return 0
    def forward(self,images,streaming=False):
        b,t=images.shape[:2]
        y,x=torch.meshgrid(torch.linspace(-.5,.5,8),torch.linspace(-.5,.5,8),indexing='ij')
        xyz=torch.stack((x,y,torch.ones_like(x)),-1)[None,None].repeat(b,t,1,1,1)
        start=self.time if streaming else 0
        c2w=torch.eye(4)[None,None].repeat(b,t,1,1);c2w[:,:,0,3]=(torch.arange(t)+start)*.1
        if streaming:self.time+=t
        k=torch.tensor([[8.,0,4],[0,8,4],[0,0,1]])[None,None].repeat(b,t,1,1)
        return dict(points=xyz,confidence=torch.ones(b,t,8,8),rgb=images,
            features=[torch.randn(b,t,4,32) for _ in range(4)],grid=(2,2),c2w=c2w,intrinsics=k)


class Renderer:
    """Small RBF fixture: real probability-channel gradients without CUDA kernels."""
    def __call__(self,gs,features,c2w,k,detach_geometry_for_masks=False):
        y,x=torch.meshgrid(torch.linspace(-.5,.5,8),torch.linspace(-.5,.5,8),indexing='ij')
        grid=torch.stack((x,y),-1)
        center=gs[:,None,:,:2]-c2w[:,:,:2,3][:,:,None,:]
        weight=torch.exp(-((center[:,:,:,None,None,:]-grid[None,None,None])**2).sum(-1)/.1)*gs[:,None,:,3,None,None]
        total=weight.sum(2).clamp_min(1e-6);alpha=(1-(-total).exp())[:,:,None]
        rgb=torch.einsum('bvnhw,bnc->bvchw',weight,gs[...,11:14]*.28209479177+.5)/total[:,:,None]
        mask_weight=weight;mask_total=total;mask_alpha=alpha
        if detach_geometry_for_masks:
            mask_weight=weight.detach();mask_total=total.detach();mask_alpha=alpha.detach()
        masks=torch.einsum('bvnhw,bnq->bvqhw',mask_weight,features)/mask_total[:,:,None]*mask_alpha
        return dict(rgb=rgb,depth=total[:,:,None]*0+1,alpha=alpha,masks=add_void_background(masks,alpha))


def test_joint_loss_optimizer_plumbing(monkeypatch):
    torch.manual_seed(3);torch.set_num_threads(2)
    c=Config(tokens_per_frame=8,object_queries=4,feature_dim=32,reconstruction_dim=32,reconstruction_layers=1,
        reconstruction_heads=4,color_layers=1,object_dim=16,object_layers=1,object_heads=4,id_slots=32,
        id_dim=16,id_layers=2,id_head_dim=8,id_relative_time_length=8,image_size=8,backbone_size=8,
        checkpoint_blocks=True,lpips_weight=0.)
    model=Model(c,Backbone(),Renderer()).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    poses=torch.eye(4)[None].repeat(8,1,1);poses[:,0,3]=torch.arange(8)*.1
    sem=torch.full((8,8,8),2);inst=torch.ones(8,8,8,dtype=torch.long)
    sem[:,:,:4]=0;inst[:,:,:4]=0
    batch=dict(inputs=dict(images=torch.rand(4,3,8,8)),supervision=dict(rgb=torch.rand(8,3,8,8),
        semantic=sem,instance=inst,c2w=poses,depth_m=torch.ones(8,1,8,8),
        intrinsics=torch.tensor([8.,8,4,4])[None].repeat(8,1)))
    before={family:next(getattr(model,family).parameters()).detach().clone() for family in ('reconstruction','objects','identity')}
    row,_=step(model,batch,optimizer)
    assert all(torch.isfinite(torch.tensor(value)) for key,value in row.items() if value is not None)
    for family,value in before.items():
        assert not torch.equal(value,next(getattr(model,family).parameters()).detach()),family
        assert row['grad/'+family]>0,family
    assert row['memory/num_gaussians']==512 and row['memory/num_reconstruction_tokens']==32
    # Exercise the actual predicted-ID + Oracle evaluation adapter on CPU.
    # Only device synchronization is replaced; generation/assignment remain real.
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    from streamid.evaluation import evaluate
    metrics=evaluate(model,batch)
    assert 'und/novel_pq' in metrics and 'diagnostic/oracle_id_novel_pq' in metrics
    assert model.memory.used==set() and model.scene_frames==[]
