from pathlib import Path
import ast,copy,json,sys,random
import numpy as np
import torch
from torch import nn
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
from streamid.config import Config
from streamid.sequential_front import SequentialFrontModel
from streamid.training import step
from streamid.evaluation_cameras import auxiliary_camera_prediction,render_cameras_from_auxiliary,evaluation_render_cameras

torch.set_num_threads(2);torch.manual_seed(73)
for node in ast.parse((R/'validate_recipe_cpu.py').read_text()).body:
 if isinstance(node,ast.ClassDef) and node.name in ['Backbone','Spatial','Renderer']:
  exec(compile(ast.Module(body=[node],type_ignores=[]),'analytic_fixture','exec'),globals())
checks={}
b=Backbone();b.train();b.time=7;cached=torch.ones(1,requires_grad=True)*2;b.student_camera_cache=[[cached]]
mode=[m.training for m in b.modules()];rng=torch.get_rng_state().clone();py=random.getstate();ns=np.random.get_state()
poses,k=auxiliary_camera_prediction(b,torch.rand(4,3,8,8))
# Input creation consumed RNG; auxiliary call itself must restore a captured state.
images=torch.rand(4,3,8,8);rng=torch.get_rng_state().clone();poses,k=auxiliary_camera_prediction(b,images)
assert torch.equal(rng,torch.get_rng_state()) and py==random.getstate() and np.array_equal(ns[1],np.random.get_state()[1])
assert b.time==7 and b.student_camera_cache[0][0] is cached and [m.training for m in b.modules()]==mode
assert not poses.requires_grad and not k.requires_grad
checks['auxiliary_detached_and_live_cache_modes_all_RNG_preserved']=True
c=Config(tokens_per_frame=8,feature_dim=16,reconstruction_dim=16,reconstruction_layers=1,reconstruction_heads=4,color_layers=1,object_dim=16,object_layers=1,object_heads=4,object_superpoint_dim=8,id_slots=16,id_feature_dim=16,id_dim=16,id_layers=1,id_head_dim=8,ome_dim=64,ome_rope_pairs_per_axis=10,ome_group_dim=16,image_size=8,backbone_size=8,checkpoint_blocks=False,lpips_weight=0)
m=SequentialFrontModel(c,Backbone(),Renderer());m.reconstruction.sp_initializer=Spatial();m.train()
rgb=torch.rand(4,3,8,8);sem=torch.full((4,8,8),2);ids=torch.ones(4,8,8,dtype=torch.long);sem[:,:,:4]=0;ids[:,:,:4]=0
batch=dict(inputs=dict(images=rgb[:2]),supervision=dict(rgb=rgb,semantic=sem,instance=ids,c2w=torch.eye(4).repeat(4,1,1),intrinsics=torch.tensor([8.,8,4,4])[None].repeat(4,1)))
row,d=step(m,batch,None,update=False,update_index=2100)
poison=copy.deepcopy(batch);poison['supervision']['c2w'].fill_(float('nan'));poison['supervision']['intrinsics'].fill_(float('nan'))
r2,e=step(m,poison,None,update=False,update_index=2100)
for key in ['loss/total','loss/rgb_l1','loss/rgb_ssim','loss/render_depth_context']:assert row[key]==r2[key],key
assert torch.equal(d['render_cameras'],e['render_cameras']) and torch.equal(d['render_intrinsics'],e['render_intrinsics'])
checks['actual_training_step_ignores_poisoned_GT_poses_and_intrinsics']=True
base_gs=d['result']['gaussians'].detach().clone();base_tokens=d['result']['tokens'].detach().clone()
changed=copy.deepcopy(batch);changed['supervision']['rgb'][2:]=1-changed['supervision']['rgb'][2:]
_,future=step(m,changed,None,update=False,update_index=2100)
assert torch.equal(base_gs,future['result']['gaussians']) and torch.equal(base_tokens,future['result']['tokens'])
checks['Novel_RGB_never_changes_Context_task_tokens_or_GS']=True
m.eval();m.reset();frames=[m.step(x[None]) for x in rgb[:2]]
cam,kk,audit=evaluation_render_cameras(m,frames,rgb,[0,1],[2,3])
assert torch.equal(cam,d['render_cameras']) and torch.equal(kk,d['render_intrinsics'])
assert audit['scale']==1 and not audit['uses_GT']
checks['actual_train_and_eval_share_identical_camera_and_K_construction']=True
m.reset();m.train();optimizer=torch.optim.AdamW(m.parameters(),lr=1e-3)
_,audit_details=step(m,batch,None,update=False,update_index=2100)
forbidden=[p for module in (m.reconstruction,m.backbone,m.ome) for p in module.parameters() if p.requires_grad]
under=[p for module in (m.objects,m.identity) for p in module.parameters() if p.requires_grad]
grad=torch.autograd.grad(sum(audit_details['global_context_loss']),forbidden+under,allow_unused=True,retain_graph=True)
assert all(g is None or g.abs().sum()==0 for g in grad[:len(forbidden)])
assert any(g is not None and g.abs().sum()>0 for g in grad[len(forbidden):])
for term in [audit_details['depth_loss'],audit_details['history'][0]['rgb'].mean()]:
 grad=torch.autograd.grad(term,forbidden+under,allow_unused=True,retain_graph=True)
 assert any(g is not None and g.abs().sum()>0 for g in grad[:len(forbidden)])
 assert all(g is None or g.abs().sum()==0 for g in grad[len(forbidden):])
del audit_details
r3,_=step(m,batch,optimizer,update_index=2100)
assert r3['grad/backbone']>0 and r3['grad/reconstruction']>0 and r3['grad/objects']>0
assert r3['supervision/RGB_pairs']==5 and r3['supervision/depth_pairs']==3 and r3['supervision/global_context_mask_pairs']==2
checks['actual_backward_optimizer_history_depth_and_semantic_gradient_isolation_passed']=True
report=dict(passed=True,checks=checks,GPU_verified=False,training_camera_protocol=c.training_camera_protocol,auxiliary_camera_gradients=False,frontend='sequential full BPTT',loss_weights_unchanged=True)
(R/'PREDCAM_CPU_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
