"""Analytic fixtures captured from 89529 validate_recipe_cpu.py; not a GPU renderer."""
class Backbone(nn.Module):
 def __init__(self):super().__init__();self.delta=nn.Parameter(torch.tensor(.02));self.reset()
 def reset(self):self.time=0
 def cache_bytes(self):return 0
 def forward(self,images,streaming=False):
  b,t=images.shape[:2];start=self.time if streaming else 0
  if streaming:self.time+=t
  pose=torch.eye(4)[None,None].repeat(b,t,1,1);pose[:,:,0,3]=(torch.arange(t)+start)*.1+self.delta
  k=torch.tensor([[8.,0,4],[0,8,4],[0,0,1]])[None,None].repeat(b,t,1,1)
  depth=(1+self.delta).expand(b,t,8,8,1)
  y,x=torch.meshgrid(torch.arange(8)+.5,torch.arange(8)+.5,indexing='ij')
  camxyz=torch.stack(((x-4)/8,(y-4)/8,torch.ones_like(x)),-1)[None,None]*depth
  points=camxyz+pose[:,:,:3,3][:,:,None,None]
  features=[images.mean((2,3,4))[:,:,None,None].expand(b,t,4,16)+torch.linspace(0,1,16)[None,None,None] for _ in range(4)]
  camera=torch.zeros(b,t,9);camera[...,7:]=1
  return dict(points=points,depth=depth,teacher_depth=depth.detach(),depth_confidence=torch.ones(b,t,8,8),confidence=torch.ones(b,t,8,8),features=features,grid=(2,2),input_rgb=images,rgb=images,c2w=pose,intrinsics=k,camera=camera,distill_depth=self.delta.square(),distill_camera=self.delta.square())

class Spatial(nn.Module):
 def __init__(self):super().__init__();self.proj=nn.Linear(16,16);self.last_clouds=[]
 def forward(self,g,context):
  self.last_clouds=[];out=[]
  for j in range(context.shape[0]):
   source=torch.tensor([0,7,8,15,32,39,48,63]);points=g['points'][0,j].reshape(-1,3)[source];origin=points.detach().mean(0);scale=points.new_tensor(1.)
   cloud=dict(points=points.detach(),origin=origin,scale=scale,source_indices=source,source_to_point=torch.arange(8),point_superpoint_ids=torch.arange(8)//(3-j),point_is_sam=torch.arange(8)//2<j+2)
   self.last_clouds.append(cloud);visual=context[j].mean(0)[None].expand(8,-1)
   out.append((points,points.new_full((8,),.1),g['input_rgb'][0,j].permute(1,2,0).reshape(-1,3)[source],visual,source,self.proj(visual)))
  return tuple(torch.stack([x[i] for x in out]) for i in range(6))

class Renderer:
 def __init__(self):self.calls=[]
 def __call__(self,gs,features,c2w,k,detach_geometry_for_masks=False):
  self.calls.append((gs.shape[1],c2w[0,:,0,3].detach().tolist()))
  y,x=torch.meshgrid(torch.linspace(-.5,.5,8),torch.linspace(-.5,.5,8),indexing='ij');grid=torch.stack((x,y),-1)
  center=gs[:,None,:,:2]-c2w[:,:,:2,3][:,:,None,:]
  weight=torch.exp(-((center[:,:,:,None,None,:]-grid[None,None,None])**2).sum(-1)/.1)*gs[:,None,:,3,None,None]
  total=weight.sum(2).clamp_min(1e-6);alpha=(1-(-total).exp())[:,:,None]
  rgb=torch.einsum('bvnhw,bnc->bvchw',weight,gs[...,11:14]*.28209479177+.5)/total[:,:,None]
  z=gs[:,None,:,2]-c2w[:,:,2,3][:,:,None]
  depth=(weight*z[:,:,:,None,None]).sum(2)[:,:,None]/total[:,:,None]
  mw=weight.detach() if detach_geometry_for_masks else weight;mt=total.detach() if detach_geometry_for_masks else total
  masks=torch.einsum('bvnhw,bnq->bvqhw',mw,features)/mt[:,:,None]
  return dict(rgb=rgb,depth=depth,alpha=alpha,masks=masks)
