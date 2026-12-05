"""CPU checks of actual new training/evaluation paths with analytic rendering.

No CUDA rasterizer, pretrained weights, SAM inference or training-quality claim.
"""
from pathlib import Path
import sys,json,copy,ast
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
import torch
from torch import nn
from streamid.additional_supervision import render_depth_consistency,context_depth_targets,historical_context_pairs
from streamid.config import Config
from streamid.model import Model
from streamid.training import step
from streamid.objects import Objects
from streamid.evaluation import evaluate
from streamid.evaluation_cameras import align_auxiliary_cameras,predicted_render_cameras
from streamid.verify_ome import contracts,geometry_contracts
from streamid.a2_superpoints import UnifiedQueryConfig,lift_context_cloud

torch.set_num_threads(2);torch.manual_seed(73);checks={}
def ok(name):checks[name]=True
# Confidence selection, scale invariance, gradients, empty and invalid inputs.
p=torch.full((1,1,1,2,5),2.,requires_grad=True);ref=torch.ones_like(p,requires_grad=True);conf=torch.arange(10.).reshape_as(p).requires_grad_();alpha=torch.ones_like(p,requires_grad=True)
loss,a=render_depth_consistency(p,alpha,ref,conf);assert a['selected_pixels']==3 and loss==1
loss.backward();assert p.grad.flatten().nonzero().flatten().tolist()==[7,8,9]
assert ref.grad is None and conf.grad is None and alpha.grad is None
scaled,_=render_depth_consistency(p.detach()*7,alpha,ref*7,conf);assert scaled==loss
z,b=render_depth_consistency(p,alpha*0,ref,conf);assert z==0 and b['selected_coverage']==0 and b['selected_pixels']==3
invalid=ref.detach().clone();invalid.fill_(float('nan'));z,b=render_depth_consistency(p,alpha,invalid,conf);assert torch.isfinite(z) and b['reference_valid_pixels']==0
try:render_depth_consistency(p*float('nan'),alpha,ref,conf);raise AssertionError('nonfinite accepted')
except FloatingPointError:pass
assert historical_context_pairs(4)==[(1,0),(2,0),(2,1),(3,0),(3,1),(3,2)]
ok('depth_top30_reference_selection_detached_targets_scale_normalization_empty_coverage_and_causal_pairs')
# Preserve coverage for reconstruction; pure SAM query provenance is separate.
xyz=torch.randn(1,1,4,4,3);xyz[...,2]=1
omega=dict(points=xyz,depth=torch.ones(1,1,4,4),confidence=torch.ones(1,1,4,4))
mask=torch.zeros(4,4,dtype=torch.bool);mask[:2]=True
cloud=lift_context_cloud(omega,torch.rand(1,1,8,2,2),torch.rand(1,1,3,4,4),UnifiedQueryConfig(dim=8,point_grid=4,uncovered_clusters=2),proposals=[[dict(mask=mask)]])
assert cloud['point_is_sam'].any() and (~cloud['point_is_sam']).any() and len(cloud['source_indices'])==16
ok('SAM_and_uncovered_cluster_provenance_retained_without_dropping_reconstruction_coverage')
small=Config(feature_dim=8,reconstruction_dim=8,object_dim=8,object_heads=2,object_layers=1,object_superpoint_dim=8,tokens_per_frame=2,checkpoint_blocks=False)
objects=Objects(small).eval();assert 'queries' not in dict(objects.named_parameters()) and 'query_pos' not in dict(objects.named_parameters())
g=dict(features=[torch.rand(1,2,4,8) for _ in range(4)],grid=(2,2),input_rgb=torch.rand(1,2,3,4,4))
base=dict(points=torch.tensor([[0.,0,1],[.1,0,1]]),scale=torch.tensor(1.),origin=torch.zeros(3),source_indices=torch.arange(4),source_to_point=torch.tensor([0,0,1,1]),point_superpoint_ids=torch.tensor([0,1]),point_is_sam=torch.tensor([True,False]))
second=dict(base,point_is_sam=torch.ones(2,dtype=torch.bool));anchor=torch.tensor([[[0,1],[0,1]]])
out=objects(g,anchor,[base,second]);assert out['query_valid'].sum(-1).tolist()==[[3,4]]
assert out['query_support'][0]['source_indices'].tolist()==[0,1] and out['query_support'][0]['stuff_indices']==(1,2)
assert out['gaussian_membership'][0,0,:,-1].eq(0).all()
changed=dict(g,features=[x.clone() for x in g['features']]);[x[:,1].add_(10) for x in changed['features']]
other=objects(changed,anchor,[base,second]);assert torch.equal(out['token_membership'][:,0],other['token_membership'][:,0])
empty=dict(base,point_is_sam=torch.zeros(2,dtype=torch.bool));out=objects(g,anchor,[empty,empty]);assert out['query_valid'].sum(-1).tolist()==[[2,2]] and out['query_support'][0]['num_superpoints']==0
ok('actual_Objects_pure_SAM_no_learned_fallback_no_coverage_queries_variable_Q_padding_causality_and_no_SAM_two_Stuff')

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
   cloud=dict(points=points.detach(),origin=origin,scale=scale,source_indices=source,source_to_point=torch.arange(8),point_superpoint_ids=torch.arange(8)//2,point_is_sam=torch.arange(8)//2<j+2)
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

c=Config(tokens_per_frame=8,feature_dim=16,reconstruction_dim=16,reconstruction_layers=1,reconstruction_heads=4,color_layers=1,object_dim=16,object_layers=1,object_heads=4,object_superpoint_dim=8,id_slots=16,id_feature_dim=16,id_dim=16,id_layers=1,id_head_dim=8,ome_dim=64,ome_rope_pairs_per_axis=10,ome_group_dim=16,image_size=8,backbone_size=8,checkpoint_blocks=False,lpips_weight=0)
model=Model(c,Backbone(),Renderer());model.reconstruction.sp_initializer=Spatial();model.train()
poses=torch.eye(4)[None].repeat(4,1,1);poses[:,0,3]=torch.arange(4)*.1
sem=torch.full((4,8,8),2);ids=torch.ones(4,8,8,dtype=torch.long);sem[:,:,:4]=0;ids[:,:,:4]=0
batch=dict(inputs=dict(images=torch.rand(2,3,8,8)),supervision=dict(rgb=torch.rand(4,3,8,8),semantic=sem,instance=ids,c2w=poses,intrinsics=torch.tensor([8.,8,4,4])[None].repeat(4,1)))
optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
# Test each extra objective's gradient path before an optimizer changes weights.
_,extra_details=step(model,batch,None,update=False,update_index=2100)
rd,cf=context_depth_targets(extra_details['result']['geometry'],c.image_size)
depth_term,_=render_depth_consistency(extra_details['context']['depth'],extra_details['context']['alpha'],rd,cf)
history_term=extra_details['history'][0]['rgb'].mean()
for name,term in [('depth',depth_term),('history',history_term)]:
 rp=list(model.reconstruction.parameters());up=list(model.objects.parameters())+list(model.identity.parameters())
 gr=torch.autograd.grad(term,rp+up,retain_graph=True,allow_unused=True)
 assert any(x is not None and x.abs().sum()>0 for x in gr[:len(rp)]),name
 assert all(x is None or x.abs().sum()==0 for x in gr[len(rp):]),name
 if name=='history' and extra_details['result']['tokens'].shape[1]>1:
  op=list(model.ome.parameters());og=torch.autograd.grad(term,op,retain_graph=True,allow_unused=True)
  assert any(x is not None and x.abs().sum()>0 for x in og),'Historical RGB must train matched OME'
ok('extra_depth_and_historical_RGB_train_reconstruction_and_OME_without_understanding_gradient')
model.renderer.calls=[]
# Actual step runs all new loss wiring, backward and optimizer; no LPIPS asset.
row,details=step(model,batch,optimizer,update_index=2100)
assert row['supervision/history_pairs']==1 and row['supervision/depth_selected_coverage']>0
assert details['history_pairs']==[(1,0)]
assert all(torch.isfinite(torch.tensor(value)) for value in row.values() if value is not None)
assert row['loss/render_depth_context']>0 and row['loss/history_context_rgb']>0
assert row['grad/reconstruction']>0 and row['grad/objects']>0
assert details['result']['query_valid'].sum(-1).tolist()==[[4,5]]
# Current Context0 uses 128 GS; history Context0 uses the updated 256-GS scene.
assert any(count==128 and abs(cam[0]-.02)<1e-5 for count,cam in model.renderer.calls)
assert model.renderer.calls[-1][0]==256 and abs(model.renderer.calls[-1][1][0]-.02)<1e-5
ok('actual_training_step_variable_Q_new_losses_backward_optimizer_and_history_uses_updated_scene')
# No GT poses/K accepted by auxiliary path; internal evaluation also ignores them.
poison=copy.deepcopy(batch);poison['supervision']['c2w'].fill_(float('nan'));poison['supervision']['intrinsics'].fill_(float('nan'))
metrics=evaluate(model,poison);assert metrics['camera/GT_camera_used']==0 and model.memory.used==set()
ok('actual_internal_evaluation_uses_predicted_cameras_ignores_poisoned_GT_poses_and_intrinsics_resets_scene')
# Exercise the SAME formal 1860 evaluator used by future GPU jobs.
import importlib.util,numpy as np
E=R.parent/'streamvggt_2view_explicitid_gsaware_sam_depth_history_siu3r1860_20261205_v1'
sys.path.insert(0,str(E));spec=importlib.util.spec_from_file_location('next_formal_eval',E/'evaluate.py');formal=importlib.util.module_from_spec(spec);spec.loader.exec_module(formal)
sample=dict(RGB=torch.rand(6,3,8,8),context_positions=[0,5],novel_positions=[1,2,3,4],GT_sem=np.full((6,8,8),3),GT_ins=np.ones((6,8,8),dtype=np.int64),GT_c2w=torch.full((6,4,4),float('nan')),GT_K=torch.full((3,3),float('nan')))
model.eval();outputs,diagnostic=formal.render_sample(model,sample,'cpu')
assert diagnostic['camera_GT_used']==0 and diagnostic['camera_scene_unchanged']==1
assert set(outputs)=={'online','final_scene'}
assert torch.equal(outputs['online']['rgb'][[1,2,3,4]],outputs['final_scene']['rgb'][[1,2,3,4]])
assert model.time==2 and len(model.scene_records)==2
ok('actual_formal_two_modes_six_views_no_GT_cameras_no_target_scene_updates_identical_Novel')
# No-task fake checks ordering, preservation and rejection of camera-only mutation.
class Fake(nn.Module):
 def __init__(self):
  super().__init__();self.c=Config(image_size=8,backbone_size=8);self.backbone=Backbone();self.time=2;self.scene_records=[{}];self.scene_frames=[{}]
  from streamid.identity import ObjectMemory
  self.memory=ObjectMemory();self.memory.used={0};self.memory.ids=[torch.tensor([0])];self.memory.class_votes={0:torch.ones(20)}
  self.gs=torch.ones(1,2,23);self.channels=torch.ones(1,2,258)
 def scene(self):return dict(gaussians=self.gs,channels=self.channels)
f=Fake().eval();pc=torch.eye(4).repeat(2,1,1);pc[1,0,3]=.1
frames=[dict(geometry=dict(c2w=p[None,None],intrinsics=torch.eye(3)[None,None])) for p in pc]
cam,k,a=predicted_render_cameras(f,frames,torch.rand(6,3,8,8),[0,5],[1,2,3,4]);assert a['auxiliary_order']==[0,5,1,2,3,4] and torch.equal(cam[[0,5]],pc)
original=f.backbone.forward
def corrupt(*args,**kwargs):f.gs.add_(1);return original(*args,**kwargs)
f.backbone.forward=corrupt
try:predicted_render_cameras(f,frames,torch.rand(6,3,8,8),[0,5],[1,2,3,4]);raise RuntimeError('scene mutation accepted')
except AssertionError:pass
try:align_auxiliary_cameras(torch.eye(4).repeat(2,1,1),torch.eye(4).repeat(6,1,1),2);raise RuntimeError('degenerate alignment accepted')
except ValueError:pass
ok('auxiliary_Context_first_order_unchanged_Context_cameras_no_task_mutation_and_fail_closed_alignment')
report=contracts(c,'cpu');assert report['passed'];geometry_contracts(c,'cpu');ok('GSaware_OME_existing_contracts_and_geometry_preserved')
# Compile every Python file without bytecode writes.
for root in [R/'source',R.parent/'streamvggt_2view_explicitid_gsaware_sam_depth_history_siu3r1860_20261205_v1']:
 for p in root.rglob('*.py'):ast.parse(p.read_text(),filename=str(p))
ok('all_Python_sources_parse')
result=dict(passed=True,checks=checks,GPU_verified=False,renderer='analytic CPU fixture; CUDA rasterizer untested',jobs_submitted=False)
(R/'NEXT_CPU_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
