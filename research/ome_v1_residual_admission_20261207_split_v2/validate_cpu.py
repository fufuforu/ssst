from pathlib import Path
import ast,copy,json,sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'source'))
from streamid.admission import Admission,AdmissionConfig,route_info,dynamic_select,footprints,score_footprints,residual_map
from streamid.config import Config
from streamid.model import Model
torch.set_num_threads(2);torch.manual_seed(42);checks={}
def ok(key):checks[key]=True;print('PASS',key,flush=True)

ch=torch.tensor([[.9,0,0,0],[0,.9,0,0],[0,0,.9,0],[0,0,0,0],[.49,.48,0,0]])
old=torch.tensor([[.9,0,0,0],[0,0,.9,0]])
route,protect,stats=route_info(ch,old,2,.05,.02)
assert protect.tolist()==[False,True,False,True,True] and route[0]==0
_,p,_=route_info(ch[:1],torch.zeros(1,4),2,.05,.02);assert p.item()
ok('ID0_new_ID_Stuff_unknown_ambiguous_protection')

cfg=AdmissionConfig(threshold=1.,tile=8)
f=dict(points=torch.tensor([[[[4.,4.]]]]).reshape(1,1,2).expand(6,-1,-1).clone(),weight=torch.full((6,1),512.),z=torch.ones(6,1))
keep,duplicates=dynamic_select(torch.tensor([2.,2.,2.,2.,2.,.2]),torch.tensor([False,False,False,True,False,False]),f,torch.zeros(6,dtype=torch.long),cfg)
assert keep.tolist()==[True,False,False,True,False,False] and duplicates>=3
more=dict(f,points=f['points'].clone());more['points'][1:,:,0]+=16
k2,_=dynamic_select(torch.ones(6)*2,torch.zeros(6,dtype=torch.bool),more,torch.arange(6),cfg)
assert k2.sum()>keep.sum()
zero,_=dynamic_select(torch.zeros(6),torch.zeros(6,dtype=torch.bool),f,torch.zeros(6,dtype=torch.long),AdmissionConfig(threshold=0))
assert zero.all()
ok('dynamic_threshold_not_TopK_duplicate_coverage_ID_depth_separation_and_zero_threshold')

# Two parent groups, child Gaussians point into opposite image halves.
gs=torch.zeros(32,23);gs[:,2]=2.;gs[:16,0]=-.6;gs[16:,0]=.6
gs[:,3]=.3;gs[:,4:7]=.04;gs[:,7]=1
image=torch.full((1,3,16,16),.5);depth=torch.full((1,1,16,16),2.);conf=torch.ones_like(depth)
K=torch.tensor([[16.,0,8],[0,16.,8],[0,0,1.]])
fp=footprints(gs,torch.eye(4),K,image,depth,conf,16)
need=torch.zeros(1,1,16,16);need[:,:,:,:8]=2
scores=score_footprints(fp,need);assert scores[0]>1.5 and scores[1]<.05
assert fp['points'].shape==(32,9,2)
behind=gs.clone();behind[:,2]=4
occluded=footprints(behind,torch.eye(4),K,image,depth,conf,16);assert occluded['weight'].sum()==0
render=dict(rgb=image.clone(),depth=depth.clone(),alpha=torch.ones_like(depth))
error,_=residual_map(render,image,depth,conf,AdmissionConfig());assert error.max()==0
bad=depth.clone();bad.fill_(float('nan'));error,_=residual_map(render,image,bad,conf*float('nan'),AdmissionConfig());assert torch.isfinite(error).all()
ok('batched_child_projection_error_localization_occlusion_and_invalid_predicted_depth')

# Exercise the unchanged real Model/OME/ID/decoder using small analytic images.
scope=dict(torch=torch,nn=nn,F=F)
for node in ast.parse((R/'reference/cpu_scene_fixtures.py').read_text()).body:
    if isinstance(node,ast.ClassDef):exec(compile(ast.Module(body=[node],type_ignores=[]),'frozen_fixture','exec'),scope)
c=Config(tokens_per_frame=8,feature_dim=16,reconstruction_dim=16,reconstruction_layers=1,reconstruction_heads=4,color_layers=1,object_dim=16,object_layers=1,object_heads=4,object_superpoint_dim=8,id_slots=16,id_feature_dim=16,id_dim=16,id_layers=1,id_head_dim=8,ome_dim=64,ome_rope_pairs_per_axis=10,ome_group_dim=16,image_size=8,backbone_size=8,checkpoint_blocks=False,lpips_weight=0)
base=Model(c,scope['Backbone'](),scope['Renderer']());base.reconstruction.sp_initializer=scope['Spatial']();base.eval()
allm=copy.deepcopy(base);allm.admission=Admission(AdmissionConfig(mode='all'))
zero=copy.deepcopy(base);zero.admission=Admission(AdmissionConfig(mode='error_after',threshold=0))
state_keys=set(base.state_dict());assert state_keys==set(allm.state_dict())==set(zero.state_dict())
images=torch.rand(3,1,3,8,8)
snapshots=[]
for image in images:
    a=base.step(image);b=allm.step(image);z=zero.step(image)
    assert torch.equal(a['online_render']['rgb'],b['online_render']['rgb'])
    assert torch.equal(a['online_prediction']['instance'],b['online_prediction']['instance'])
    assert torch.equal(base.scene()['gaussians'],allm.scene()['gaussians'])
    assert torch.equal(base.scene()['gaussians'],zero.scene()['gaussians'])
    assert base.memory.used==allm.memory.used==zero.memory.used
    snapshots.append(base.scene()['gaussians'].clone())
assert all('tokens' not in f and 'gaussians' not in f for f in allm.scene_frames)
assert allm.scene()['num_tokens']==24
ok('actual_Model_OME_ID_all_and_zero_threshold_bitwise_parity_no_hidden_rejected_debug_tokens')
zero.reset();assert zero.admission.frame==0 and not zero.scene_records
ok('reset_has_no_cross_scene_state_or_RNG_leak')

report=dict(passed=True,checks=checks,GPU_verified=False,training_updates=0)
(R/'CPU_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
