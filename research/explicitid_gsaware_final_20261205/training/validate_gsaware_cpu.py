import sys,json,hashlib,importlib.util,ast
from pathlib import Path
R=Path(__file__).resolve().parent;B=Path('/space/mawb/streamvggt_2view_a2causal_20261204_v1');OLD=Path('/space/mawb/a2causal_gsaware_reference_20261204')
sys.path.insert(0,str(R/'source'))
import torch
from torch import nn
from streamid.config import Config
from streamid.model import Model
from streamid.ome import ObjectMemoryExpansion,record_from_frame,decode_records
from streamid.verify_ome import contracts,geometry_contracts,record,decoder,metadata_matches
from streamid.rendering import global_channels

torch.set_num_threads(2);torch.manual_seed(42)
c=Config(reconstruction_dim=32,ome_dim=64,ome_rope_pairs_per_axis=10,children=16,id_slots=8,tokens_per_frame=4,checkpoint_blocks=False)
report=contracts(c,'cpu');report['checks']+=geometry_contracts(c,'cpu')
for n in ['gaussian_geometry.py','vendor/s2tok/rope3d.py','reconstruction.py']:
 assert (R/'source/streamid'/n).read_bytes()==(OLD/'source/streamid'/n).read_bytes(),n
for n in ['objects.py','identity.py','losses.py','rendering.py','diagnostics.py','evaluation.py','data.py','distilled_backbone.py','backbone.py','cameras.py','checkpoint_shards.py']:
 assert (R/'source/streamid'/n).read_bytes()==(B/'source/streamid'/n).read_bytes(),n
report['checks']+=['exact_89321_geometry_RoPE_and_head_decoder','A2_understanding_mask_postprocess_unchanged_explicit_identity_tested_separately']
base_config=next(x for x in ast.parse((B/'source/streamid/config.py').read_text()).body if isinstance(x,ast.ClassDef))
for field in base_config.body:
 if isinstance(field,ast.AnnAssign):assert Config().to_dict()[field.target.id]==ast.literal_eval(field.value),field.target.id
report['checks'].append('all_base_configuration_fields_identical')
# Sigmoid channels need not sum to1. Stuff1/last channel must also suppress
# instance attention if dominant; all-zero spatial tokens remain unassigned.
ome=ObjectMemoryExpansion(c).eval();channels=torch.zeros(5,c.id_slots+2)
channels[0,0]=.8;channels[0,1]=.7
channels[1,-1]=.95;channels[1,0]=.8
channels[2,-2]=.8;channels[2,1]=.7
channels[4,1]=.9
assert ome.routes(channels).tolist()==[0,-1,-1,-1,1]
report['checks'].append('independent_sigmoid_all_channels_routing_no_void_both_Stuff_excluded')
# Actual training_scenes must equal causal functional replay, with old scene
# snapshots unchanged after later history updates. No duplication of full scene.
decode=decoder(c,'cpu');frames=[record(c,[0,0,1,-1],'cpu',decode) for _ in range(3)]
result={key:torch.stack([r[key] for r in frames])[None] for key in ['tokens','color_tokens','anchors']}
result['anchor_radii']=torch.stack([r['radii'] for r in frames])[None]
result['gaussians']=torch.stack([decode.decode_tokens(r['tokens'][None],r['color_tokens'][None],r['anchors'][None],r['radii'][None])[0] for r in frames])[None]
channels=torch.cat([r['channels'].repeat_interleave(c.children,0) for r in frames])[None]
model=Model.__new__(Model);nn.Module.__init__(model);model.c=c;model.reconstruction=decode;model.ome=ome
scenes,stats=model.training_scenes(result,channels);assert [s['num_tokens'] for s in scenes]==[4,8,12]
records=[]
for t in range(3):
 current=record_from_frame(result,t,channels[0,t*4*c.children:(t+1)*4*c.children],c.children)
 records,_,_=ome.append(records,current,decode);manual=metadata_matches(records,decode,c)
 assert torch.allclose(scenes[t]['gaussians'],manual['gaussians'],atol=1e-6)
 assert torch.equal(scenes[t]['channels'],manual['channels'])
changed={k:v.detach().clone() for k,v in result.items()};changed['tokens'][:,1:]+=10;changed['color_tokens'][:,1:]-=5
other,_=model.training_scenes(changed,channels)
assert torch.equal(scenes[0]['gaussians'],other[0]['gaussians'])
single,_=model.training_scenes({k:v[:,:1] for k,v in result.items()},channels[:,:4*c.children])
assert torch.equal(single[0]['gaussians'],scenes[0]['gaussians'])
# Real RGB-like objective reaches the OME group encoder, but no membership
# gradient via OME QK/routing/gates (understanding/reconstruction isolation).
a=record(c,[0,0,1,-1],'cpu',decode);b=record(c,[0,0,2,-1],'cpu',decode)
a['channels']=a['channels'].requires_grad_();b['channels']=b['channels'].requires_grad_()
updated,_,_=ome.append([a],b,decode);gs=decode_records(decode,updated,c.children)['gaussians']
grad=torch.autograd.grad(gs.square().mean(),[a['channels'],b['channels']]+list(ome.group_encoder.parameters()),allow_unused=True)
assert grad[0] is None and grad[1] is None and any(g is not None and bool(g.abs().sum()>0) for g in grad[2:])
report['checks']+=['three_frame_training_scenes_equals_online_replay','first_scene_immutable_under_future_changes','clip_reset_and_all_tokens_once','RGB_to_OME_but_not_membership_routing']
# Common task initialization is identical to new baseline (no teacher allocation).
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=module('streamid.baseline_compare',B/'source/streamid/model.py')
class Dummy(nn.Module):
 def reset(self):pass
small=Config(feature_dim=32,reconstruction_dim=32,reconstruction_heads=4,reconstruction_layers=1,color_layers=1,
 object_dim=32,object_heads=4,object_layers=1,object_superpoint_dim=32,object_queries=6,tokens_per_frame=4,
 image_size=4,rgb_patch_size=2,id_feature_dim=32,id_dim=32,id_head_dim=8,id_layers=2,id_slots=8,ome_dim=64,ome_rope_pairs_per_axis=10,checkpoint_blocks=False)
torch.manual_seed(42);old_model=base.Model(small,Dummy())
torch.manual_seed(42);new_model=Model(small,Dummy())
common=old_model.state_dict();actual=new_model.state_dict()
for key,value in common.items():
 if not key.startswith('identity.'):assert torch.equal(value,actual[key]),key
assert all(torch.equal(v,new_model.identity.projection.state_dict()[k]) for k,v in old_model.identity.input_projection.state_dict().items())
assert set(actual)-set(common) and all(k.startswith(('ome.','identity.')) for k in set(actual)-set(common))
report['common_initial_state_tensors']=sum(not k.startswith('identity.') for k in common);report['checks'].append('fresh_seed42_all_common_model_initializations_identical')
# Full reconstruction forward is numerically equivalent to baseline's original
# decoder before updates; stub only SAM allocation so no GPU/frozen assets needed.
oldrecon=module('streamid.baseline_reconstruction',B/'source/streamid/reconstruction.py')
class Init(nn.Module):
 last_clouds=[]
 def forward(self,g,context):
  bt=context.shape[0];n=4;mu=context.new_zeros(bt,n,3);mu[...,2]=1
  return mu,context.new_full((bt,n),.1),context.new_ones(bt,n,3)*.5,context[:,:n],torch.arange(n).repeat(bt,1),torch.zeros_like(context[:,:n])
torch.manual_seed(42);old_r=oldrecon.Reconstruction(small).eval()
new_r=new_model.reconstruction.eval();new_r.load_state_dict(old_r.state_dict(),strict=True)
old_r.sp_initializer=Init();new_r.sp_initializer=Init()
g=dict(points=torch.rand(1,2,2,2,3),features=[torch.randn(1,2,4,32) for _ in range(4)],rgb=torch.rand(1,2,3,2,2),input_rgb=torch.rand(1,2,3,4,4),intrinsics=torch.eye(3).repeat(1,2,1,1),c2w=torch.eye(4).repeat(1,2,1,1))
with torch.no_grad():x=old_r(g);y=new_r(g)
for key in ['tokens','color_tokens','gaussians','anchors','anchor_radii','anchor_source']:
 assert torch.allclose(x[key],y[key],atol=1e-6),key
report['checks'].append('actual_reconstruction_forward_decode_refactor_matches_baseline')
for p in (R/'source').rglob('*.py'):compile(p.read_text(),str(p),'exec')
report['GPU_forward_verified']=False
(R/'GSAWARE_CPU_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
