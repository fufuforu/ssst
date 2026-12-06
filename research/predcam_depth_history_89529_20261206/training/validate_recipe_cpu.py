"""Actual v2 recipe path, reference-code parity and gradient isolation on CPU."""
from pathlib import Path
from types import SimpleNamespace
import ast,sys,json,copy,importlib.util
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from streamid.config import Config
from streamid.objects import Objects
from streamid.model import Model
from streamid.training import step
from streamid.additional_supervision import context_depth_targets,render_depth_consistency,context_render_pairs
from streamid.evaluation import evaluate
from streamid.evaluation_cameras import align_auxiliary_cameras,predicted_render_cameras
from streamid.a2_superpoints import UnifiedQueryConfig,lift_context_cloud,SuperpointQueryInitializer
from streamid.verify_ome import contracts,geometry_contracts
from streamid.recipe import ssim_loss

torch.set_num_threads(2);torch.manual_seed(73);checks={}
def ok(name):checks[name]=True
assert not hasattr(Config(),'history_context_weight')
assert context_render_pairs(2)==[(0,0),(1,0),(1,1)]
# Run the unmodified official AnySplat forward function; only framework imports
# and annotations are removed. Its MSE body and detach branch are untouched.
tree=ast.parse((R/'reference/AnySplat/src/loss/loss_depth_consis.py').read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='LossDepthConsis')
fn=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward'));fn.name='official_forward';fn.returns=None
for a in fn.args.args:a.annotation=None
scope=dict(torch=torch,F=F);exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'official_anysplat','exec'),scope)
p=torch.full((1,1,1,2,5),2.,requires_grad=True);ref=torch.ones_like(p,requires_grad=True);conf=torch.arange(10.).reshape_as(p).requires_grad_();alpha=torch.zeros_like(p)
for detach in [False,True]:
 loss,audit=render_depth_consistency(p,ref,conf,detach=detach,alpha=alpha)
 mask=torch.zeros(1,1,2,5,dtype=torch.bool);mask.flatten()[-3:]=True
 official=scope['official_forward'](SimpleNamespace(cfg=SimpleNamespace(apply_after_step=0,not_use_valid_mask=False,detach=detach,loss_type='MSE',weight=.1)),SimpleNamespace(depth=p[:,:,0]),dict(context=dict(image=torch.zeros(1,1,3,2,5),valid_mask=torch.zeros_like(mask))),None,dict(depth=ref[:,:,0,...,None],distill_infos=dict(conf_mask=mask)),0)
 assert torch.equal(loss*.1,official) and audit['selected_pixels']==3 and audit['used_pixels']==3
 ours=torch.autograd.grad(loss*.1,[p,ref],allow_unused=True,retain_graph=True);theirs=torch.autograd.grad(official,[p,ref],allow_unused=True,retain_graph=True)
 for x,y in zip(ours,theirs):
  if x is None or y is None:assert x is y
  else:torch.testing.assert_close(x,y)
 assert (ours[1] is None)==detach
scaled,_=render_depth_consistency(p*7,ref*7,conf);assert scaled==49
try:render_depth_consistency(p,ref*float('nan'),conf);raise RuntimeError('invalid reference accepted')
except ValueError:pass
try:render_depth_consistency(p*float('nan'),ref,conf);raise RuntimeError('invalid renderer accepted')
except FloatingPointError:pass
ok('official_AnySplat_MSE_forward_value_and_gradients_parity_both_detach_settings_no_alpha_no_normalization')
# Exact A2 source, actual train chain captured under reference/A2.
original=R/'reference/A2/model_code/tokengs/models/unified_superpoints.py'
assert original.read_bytes()==(R/'source/streamid/a2_superpoints.py').read_bytes()
assert UnifiedQueryConfig().to_dict()==json.loads((R/'reference/A2/TRAINING_CONFIG.json').read_text())['config']
spec=importlib.util.spec_from_file_location('original_a2_sp',original);a2=importlib.util.module_from_spec(spec);sys.modules[spec.name]=a2;spec.loader.exec_module(a2)
xyz=torch.randn(1,1,4,4,3);xyz[...,2]=1;omega=dict(points=xyz,depth=torch.ones(1,1,4,4),confidence=torch.ones(1,1,4,4))
mask=torch.zeros(4,4,dtype=torch.bool);mask[:2]=True
features=torch.rand(1,1,8,2,2);rgb=torch.rand(1,1,3,4,4);cfg=UnifiedQueryConfig(dim=8,point_grid=4,uncovered_clusters=2)
cloud=lift_context_cloud(omega,features,rgb,cfg,proposals=[[dict(mask=mask)]])
reference=a2.lift_context_cloud(omega,features,rgb,a2.UnifiedQueryConfig(**cfg.to_dict()),proposals=[[dict(mask=mask)]])
for key,value in cloud.items():
 if torch.is_tensor(value):assert torch.equal(value,reference[key]),key
 else:assert value==reference[key]
ours=SuperpointQueryInitializer(cfg);theirs=a2.SuperpointQueryInitializer(a2.UnifiedQueryConfig(**cfg.to_dict()));theirs.load_state_dict(ours.state_dict())
for key,value in ours(cloud).items():
 if torch.is_tensor(value):torch.testing.assert_close(value,theirs(reference)[key],rtol=0,atol=0)
ok('original_A2_lift_and_pool_exact_parity_including_XYZRGB_uncovered_clusters')
small=Config(feature_dim=8,reconstruction_dim=8,object_dim=8,object_heads=2,object_layers=1,object_superpoint_dim=8,tokens_per_frame=2,checkpoint_blocks=False)
obj=Objects(small).eval();assert not any(n in dict(obj.named_parameters()) for n in ['queries','query_pos','stuff_pos'])
g=dict(features=[torch.rand(1,2,4,8) for _ in range(4)],grid=(2,2),input_rgb=torch.rand(1,2,3,4,4))
base=dict(points=torch.tensor([[0.,0,1],[.1,0,1]]),scale=torch.tensor(1.),origin=torch.zeros(3),source_indices=torch.arange(4),source_to_point=torch.tensor([0,0,1,1]),point_superpoint_ids=torch.tensor([0,1]))
coarse=dict(base,point_superpoint_ids=torch.zeros(2,dtype=torch.long));anchor=torch.tensor([[[0,1],[0,1]]])
out=obj(g,anchor,[coarse,base]);assert out['query_valid'].sum(-1).tolist()==[[3,4]]
assert out['query_support'][0]['source_indices'].tolist()==[0,1,2,3] and out['token_membership'][0,0,:,-1].eq(0).all()
changed=dict(g,features=[x.clone() for x in g['features']]);[x[:,1].add_(10) for x in changed['features']]
other=obj(changed,anchor,[coarse,base]);assert torch.equal(out['token_membership'][:,0],other['token_membership'][:,0])
# Execute the original A2 Stuff initialization statement, not a guessed formula.
source=ast.parse((R/'reference/A2/model_code/tokengs/models/qp_anchor_joint4.py').read_text())
assign=next(n for n in ast.walk(source) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='stuff' for t in n.targets))
memory=torch.randn(1,4,8);fg=dict(g,grid=(2,2),input_rgb=g['input_rgb'][:,:1]);q,pos,counts=obj.initialize_queries(memory,fg,[base])
fm=memory.transpose(1,2).reshape(1,1,8,2,2);scope=dict(self=SimpleNamespace(panoptic=SimpleNamespace(stuff_ln=obj.stuff_ln,stuff_seed=obj.stuff_seed)),fm=fm)
exec(compile(ast.Module(body=[assign],type_ignores=[]),'A2_Stuff_assignment','exec'),scope)
assert torch.equal(q[0,-2:],scope['stuff'][0]) and pos[0,-2:].eq(0).all()
uncovered_cloud=lift_context_cloud(omega,features,rgb,cfg,proposals=[[]])
empty_q,_,empty_counts=obj.initialize_queries(memory,fg,[uncovered_cloud])
assert empty_counts==[2] and empty_q.shape[1]==4
ok('no_SAM_proposals_still_use_original_A2_XYZRGB_queries')
ok('actual_Objects_dynamic_Q_all_A2_regions_no_fallback_and_original_Stuff_statement_parity_no_future_influence')
# Reuse analytic test fixtures only, not v1's recipe assertions.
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

c=Config(tokens_per_frame=8,feature_dim=16,reconstruction_dim=16,reconstruction_layers=1,reconstruction_heads=4,color_layers=1,object_dim=16,object_layers=1,object_heads=4,object_superpoint_dim=8,id_slots=16,id_feature_dim=16,id_dim=16,id_layers=1,id_head_dim=8,ome_dim=64,ome_rope_pairs_per_axis=10,ome_group_dim=16,image_size=8,backbone_size=8,checkpoint_blocks=False,lpips_weight=0)
model=Model(c,Backbone(),Renderer());model.reconstruction.sp_initializer=Spatial();model.train()
poses=torch.eye(4)[None].repeat(4,1,1);poses[:,0,3]=torch.arange(4)*.1
sem=torch.full((4,8,8),2);ids=torch.ones(4,8,8,dtype=torch.long);sem[:,:,:4]=0;ids[:,:,:4]=0
batch=dict(inputs=dict(images=torch.rand(2,3,8,8)),supervision=dict(rgb=torch.rand(4,3,8,8),semantic=sem,instance=ids,c2w=poses,intrinsics=torch.tensor([8.,8,4,4])[None].repeat(4,1)))
_,details=step(model,batch,None,update=False,update_index=2100)
assert details['render_pairs']==[(0,0),(1,0),(1,1)] and details['history_pairs']==[(1,0)]
assert details['rgb_pairs'].shape[1]==5 and details['result']['query_valid'].sum(-1).tolist()==[[5,6]]
# New history global Mask must train membership and zero all geometry/OME grads.
forbidden=[p for module in (model.reconstruction,model.backbone,model.ome) for p in module.parameters() if p.requires_grad]
under=[p for p in model.objects.parameters() if p.requires_grad]
maskloss=sum(details['global_context_loss']);gr=torch.autograd.grad(maskloss,forbidden+under,retain_graph=True,allow_unused=True)
assert all(x is None or x.abs().sum()==0 for x in gr[:len(forbidden)])
assert any(x is not None and x.abs().sum()>0 for x in gr[len(forbidden):])
# Depth reference retains gradients and both new reconstruction terms isolate objects.
for name,term in [('depth',details['depth_loss']),('history',details['history'][0]['rgb'].mean())]:
 probes=list(model.reconstruction.parameters())+list(model.ome.parameters());up=list(model.objects.parameters())+list(model.identity.parameters())
 grads=torch.autograd.grad(term,probes+up,retain_graph=True,allow_unused=True)
 assert any(x is not None and x.abs().sum()>0 for x in grads[:len(probes)])
 assert all(x is None or x.abs().sum()==0 for x in grads[len(probes):])
reference_grad=torch.autograd.grad(details['depth_loss'],details['result']['geometry']['depth'],retain_graph=True)[0];assert reference_grad.abs().sum()>0
# First prefix loss cannot acquire future Context dependence.
first=details['context_pairs'][0]['rgb'].sum();depth=details['result']['geometry']['depth']
gr=torch.autograd.grad(first,depth,retain_graph=True)[0];assert gr[:,1].eq(0).all()
optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3);row,details=step(model,batch,optimizer,update_index=2100)
assert row['supervision/RGB_pairs']==5 and row['supervision/depth_pairs']==3 and row['supervision/global_context_mask_pairs']==2
assert abs(row['loss/rgb_l1']-float((details['rgb_pairs']-details['target_pairs']).abs().mean()))<1e-7
assert abs(row['loss/rgb_ssim']-float(ssim_loss(details['rgb_pairs'].flatten(0,1),details['target_pairs'].flatten(0,1))))<1e-7
assert row['loss/render_depth_context']>0 and row['supervision/depth_selected_coverage']==1
assert all(torch.isfinite(torch.tensor(value)) for value in row.values() if value is not None)
ok('actual_step_5_equal_RGB_pairs_3_equal_depth_pairs_2_global_masks_history_gradients_isolation_no_future_geometry_optimizer')
# Repeat causal camera check: identity/pure rotation remains observable as unit scale.
identity=torch.eye(4).repeat(2,1,1);cam,report=align_auxiliary_cameras(identity,torch.eye(4).repeat(6,1,1),2)
assert report['scale']==1 and report['repeated_Context_consistent']
poison=copy.deepcopy(batch);poison['supervision']['c2w'].fill_(float('nan'));poison['supervision']['intrinsics'].fill_(float('nan'))
metrics=evaluate(model,poison);assert metrics['camera/GT_camera_used']==0 and metrics['camera/repeated_Context_consistent']==1
metrics=evaluate(model,batch,camera_protocol='gt_aligned');assert metrics['camera/GT_camera_used']==1 and metrics['camera/predicted_target_RGB_camera_only']==0
ok('causal_Context_repeat_unit_scale_including_degenerate_signed_mean_and_internal_both_camera_protocols')
E=R.parent/'streamvggt_2view_explicitid_gsaware_predcam_depth_history_siu3r1860_20261206_v3';sys.path.insert(0,str(E))
spec=importlib.util.spec_from_file_location('formal_v2',E/'evaluate.py');formal=importlib.util.module_from_spec(spec);spec.loader.exec_module(formal)
poses=torch.eye(4).repeat(6,1,1);poses[:,0,3]=torch.arange(6)*.1
sample=dict(RGB=torch.rand(6,3,8,8),context_positions=[0,5],novel_positions=[1,2,3,4],GT_sem=np.full((6,8,8),3),GT_ins=np.ones((6,8,8),dtype=np.int64),GT_c2w=poses,GT_K=torch.tensor([[8.,0,4],[0,8,4],[0,0,1]]))
for policy in ['anysplat_style_existing_causal_student','gt_aligned']:
 model.eval();outputs,diag=formal.render_sample(model,sample,'cpu',policy)
 assert set(outputs)=={'online','final_scene'} and model.time==2 and len(model.scene_records)==2
 assert torch.equal(outputs['online']['rgb'][[1,2,3,4]],outputs['final_scene']['rgb'][[1,2,3,4]])
 assert diag['camera_scene_unchanged']==1 and diag['camera_GT_used']==int(policy=='gt_aligned')
 if policy!='gt_aligned':assert diag['camera_scale']==1
ok('actual_formal_both_camera_entries_Online_FinalScene_Novel_never_added_to_task_scene')
assert contracts(c,'cpu')['passed'];geometry_contracts(c,'cpu');ok('existing_GSaware_OME_contracts_preserved')
for root in [R/'source',E]:
 for p in root.rglob('*.py'):ast.parse(p.read_text(),filename=str(p))
result=dict(passed=True,checks=checks,GPU_verified=False,renderer='analytic CPU fixtures; actual CUDA preflight required')
(R/'RECIPE_CPU_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
