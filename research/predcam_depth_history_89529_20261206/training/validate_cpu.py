"""Behavioral correctness and exact A2 function parity, no GPU/large weights."""
import ast,json,sys,copy
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'source'))
import torch
torch.set_num_threads(2)
import torch.nn.functional as F
from streamid.config import Config
from streamid.losses import frame_loss,gt_objects,teacher_forced_scene
from streamid.rendering import global_channels,alpha_normalize_membership,context_mask_nms,assemble,Renderer
from streamid.identity import Identity,teacher_labels,ObjectMemory,assign_words
A2=Path('/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/A2/model_code')
checks={}
def checked(name):checks[name]=True
# Actual A2 source functions are loaded without old model/asset side effects.
def functions(file,names,scope):
    tree=ast.parse((A2/file).read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(file),'exec'),scope);return scope
c=Config();sem=torch.tensor([[2,2,2,2],[2,2,3,3],[0,0,1,1],[255,255,1,1]])
ins=torch.where(sem==2,torch.tensor(7),torch.where(sem==3,torch.tensor(9),torch.tensor(0)))
# Source queries0&1 support GT7, q2 supports GT9, q3 is negative.
source=torch.tensor([0,1,2,3,6,7,8,9]);sp=torch.tensor([0,0,1,1,2,2,3,3])
meta=dict(num_superpoints=4,stuff_indices=(4,5),source_indices=source,source_superpoint_ids=sp)
torch.manual_seed(42);logits=torch.randn(6,21,requires_grad=True);mask=torch.rand(6,4,4,requires_grad=True)
new=frame_loss(logits,mask,sem,ins,c,support=meta)
assert new['matched_ids'].tolist()==[7,7,9,0,0,0]
gt=new['gt'];targets=dict(gt_classes=[gt['classes'][2:]],gt_instance_ids=[gt['ids'][2:]],gt_pixel_masks=gt['masks'][2:][None,:,None],valid_pixels=gt['valid'][None,None])
scope=dict(torch=torch,F=F,build_context_instance_targets=lambda batch:targets,_probability=lambda x:x.clamp(1e-6,1-1e-6))
functions(Path('tokengs/models/unified_query_loss.py'),['support_relation','unified_instance_loss'],scope)
from types import SimpleNamespace
cfg=SimpleNamespace(support_purity=.5,support_matching=True,matching_mode='source_many_to_one')
pred=dict(thing_logits19=logits[:4,2:][None],num_thing_queries=4,region_mass=mask[None,None],
    cloud=dict(source_indices=source),superpoints=dict(source_superpoint_ids=sp))
batch=dict(semantic_label_all=sem[None,None],instance_label_all=ins[None,None],understanding_context_views=1)
oldloss,old=scope['unified_instance_loss'](pred,batch,cfg)
for nk,ok in [('classification','loss_classification'),('thing_bce','loss_thing_bce'),('thing_dice','loss_thing_dice'),('stuff_bce','loss_stuff_bce'),('stuff_dice','loss_stuff_dice')]:
    assert torch.allclose(new[nk],old[ok],atol=1e-6),(nk,new[nk],old[ok])
newtotal=.2*new['classification']+.5*(new['mask_bce']+new['mask_dice']);assert torch.allclose(newtotal,oldloss,atol=1e-6)
newtotal.backward();assert mask.grad is not None and mask.grad[:3].abs().sum()>0
checked('exact_A2_many_to_one_classification_mask_loss_parity')
with torch.autocast('cpu',dtype=torch.bfloat16):
    amp=frame_loss(logits.detach().bfloat16(),mask.detach().bfloat16(),sem,ins,c,support=meta)
assert amp['mask_bce'].dtype==torch.float32 and torch.isfinite(amp['mask_bce'])
checked('loss_FP32_inside_outer_autocast')
# Adding 30 identical negative fallback queries must not increase background weight.
l=torch.cat((logits.detach(),logits.detach()[3:4].repeat(30,1)));m=torch.cat((mask.detach(),mask.detach()[3:4].repeat(30,1,1)))
more=frame_loss(l,m,sem,ins,c,support=meta)
assert torch.allclose(new['classification'],more['classification'],atol=1e-6)
checked('negative_count_invariant_classification')
# Query-wise sigmoid can overlap; child memberships share parent exactly.
z=torch.tensor([[2.,2.,-2.]],requires_grad=True);p=z.sigmoid();assert float(p.sum())>1
assert torch.equal(p.repeat_interleave(16,0).reshape(1,16,3)[:,0],p)
a=alpha_normalize_membership(torch.tensor([.32,.32]),torch.tensor([.4]));assert torch.allclose(a,torch.tensor([.8,.8]))
assert not alpha_normalize_membership(torch.zeros(2),torch.zeros(1)).any()
checked('independent_sigmoid_alpha_and_transparent_pixels')
# Per-GS same-ID duplicate routing uses max, sparse unused channels, no void.
m=torch.tensor([[.7,.8,.2,.1]],requires_grad=True);classes=torch.tensor([2,2,0,1]);ids=torch.tensor([0,0,8,8])
g=global_channels(m,classes,ids,8);assert g.shape==(1,10) and torch.allclose(g[0,[0,8,9]],torch.tensor([.8,.2,.1]))
g.sum().backward();assert torch.equal(m.grad,torch.tensor([[0.,1.,1.,1.]]))
checked('global_duplicate_max_aggregation_and_gradients')
# Exact A2 NMS and packed assembly parity including duplicate suppression/area.
p=torch.zeros(6,21);p[:4,2]=.8;p[:4,20]=.2;p[4,0]=1;p[5,1]=1
regions=torch.rand(1,6,4,4);regions[:,1]=regions[:,0];alpha=torch.ones(1,1,4,4)
things=torch.tensor([1,1,1,1,0,0],dtype=torch.bool)
oldscope=functions(Path('tokengs/models/unified_query_nms.py'),['context_mask_nms'],dict(torch=torch))
oldkeep,_=oldscope['context_mask_nms'](p[:4,2:][None],regions[None],alpha[None],.7)
keep,_=context_mask_nms(p,regions[0],alpha[0,0],things,.7);assert torch.equal(keep[:4],oldkeep)
assembled=assemble(regions,alpha,p,things,(4,5),keep)
oldassembly=functions(Path('scripts/export_object_locus_v3_set_official.py'),['assemble_panoptic'],dict(torch=torch))
o=dict(region_mass=regions[None],alpha=alpha[None],p_class=p[:4,2:][None],semantic_scores=torch.ones(1,1,20,4,4),instance_eligible=oldkeep)
os,oi,_=oldassembly['assemble_panoptic'](o)
os=torch.where(os==20,torch.tensor(255),os);assert torch.equal(os,assembled['semantic']) and torch.equal(oi,assembled['instance'])
assert int(assembled['kept'][:2].sum())<=1
checked('exact_A2_NMS_assembly_parity_and_pre_ID_deduplication')
# MOTIP supports duplicated GT IDs independently; history retains duplicates.
csmall=Config(object_dim=32,reconstruction_dim=32,ome_dim=64,ome_rope_pairs_per_axis=10,tokens_per_frame=2,id_feature_dim=32,id_dim=32,id_head_dim=8,id_layers=2,id_slots=8,checkpoint_blocks=False)
idmodel=Identity(csmall);features=torch.randn(2,3,32,requires_grad=True);gtid=torch.tensor([[7,7,9],[7,7,9]]);valid=torch.ones(2,3,dtype=torch.bool)
info=idmodel.training_clip(features,gtid,valid,torch.Generator().manual_seed(42))
assert info['memory_ids'][0,0]==info['memory_ids'][0,1] and info['targets'][1,0]==info['targets'][1,1]
assert int(info['eligible'].sum())==3;info['loss'].backward();assert bool((features.grad[1].abs().sum(-1)>0).all())
words=assign_words(torch.zeros(3,9),set(),8,.1);assert len(words.unique())==3
checked('MOTIP_many_to_one_training_per_query_gradients_and_unique_inference_assignment')
# Scene prefix cannot contain future GS/features and old membership remains differentiable.
gs=torch.randn(1,2,2,23,requires_grad=True);members=torch.rand(1,2,2,4,requires_grad=True)
result=dict(gaussians=gs,gaussian_membership=members)
rows=[dict(labels=classes,rows=torch.arange(4)) for _ in range(2)]
diag=dict(matches=rows,id=dict(memory_ids=torch.tensor([[0,0,8,8],[0,0,8,8]])))
g1,ch1=teacher_forced_scene(result,diag,8,1);g2,ch2=teacher_forced_scene(result,diag,8,2)
assert g1.shape[1]==2 and g2.shape[1]==4 and torch.equal(g1,gs[:,0])
(ch2.sum()+g1.sum()).backward();assert gs.grad[:,1].abs().sum()==0 and members.grad[:,0].abs().sum()>0
future=dict(result,gaussians=gs.detach().clone(),gaussian_membership=members.detach().clone());future['gaussians'][:,1]+=100;future['gaussian_membership'][:,1]=0
fg,fc=teacher_forced_scene(future,diag,8,1);assert torch.equal(fg,g1) and torch.equal(fc,ch1)
checked('causal_prefix_counts_no_future_GS_and_historical_membership_gradients')
# Rendering isolates GS, views AND intrinsics for masks while preserving RGB grads.
class Native:
    def render(self,g,v,b,k):
        x=(g.sum()+v.sum()+k.sum()).reshape(1,1,1,1,1)
        return dict(images_pred=x.expand(1,1,3,1,1),depths_pred=x)
    def render_feature_channels(self,g,f,v,k):
        mass=(f.mean(1)+(g.sum()+v.sum()+k.sum())*.001)[:,None,:,None,None]
        return dict(images_pred=mass,alphas_pred=torch.ones(1,1,1,1,1))
r=Renderer.__new__(Renderer);r.native=Native();gs=torch.rand(1,2,23,requires_grad=True)
f=torch.full((1,2,3),.2,requires_grad=True);cam=torch.eye(4).reshape(1,1,4,4).requires_grad_();k=torch.eye(3).reshape(1,1,3,3).requires_grad_()
out=r(gs,f,cam,k,True);gr=torch.autograd.grad(out['masks'].sum(),[gs,cam,k,f],allow_unused=True,retain_graph=True)
assert all(x is None for x in gr[:3]) and gr[3].abs().sum()>0
rgbgr=torch.autograd.grad(out['rgb'].sum(),[gs,cam,k]);assert all(x.abs().sum()>0 for x in rgbgr)
checked('mask_geometry_camera_intrinsics_gradient_isolation_RGB_preserved')
# Run the real Object module at small dimensions: role layout, Q channels,
# source metadata, shared children, and no future-frame descriptor influence.
from streamid.objects import Objects
small=Config(feature_dim=8,reconstruction_dim=8,object_dim=8,object_heads=2,object_layers=1,object_superpoint_dim=8,tokens_per_frame=2,object_queries=0,checkpoint_blocks=False)
obj=Objects(small).eval()
geometry=dict(features=[torch.randn(1,2,4,8) for _ in range(4)],grid=(2,2),input_rgb=torch.rand(1,2,3,4,4))
cloud=dict(points=torch.tensor([[0.,0.,1.],[.1,0.,1.]]),scale=torch.tensor(1.),origin=torch.zeros(3),source_indices=torch.arange(4),source_to_point=torch.tensor([0,0,1,1]),point_superpoint_ids=torch.tensor([0,1]),point_is_sam=torch.ones(2,dtype=torch.bool))
anchor=torch.tensor([[[0,1],[0,1]]]);objects=obj(geometry,anchor,[cloud,cloud])
assert objects['token_membership'].shape==(1,2,2,4) and objects['gaussian_membership'].shape==(1,2,32,4)
assert len(objects['query_support'])==2 and objects['query_support'][0]['stuff_indices']==(2,3)
assert objects['class_logits'][0,0,2].argmax()==0 and objects['class_logits'][0,0,3].argmax()==1
assert torch.allclose(objects['token_membership'],objects['mask_logits'].sigmoid())
changed=dict(geometry,features=[x.detach().clone() for x in geometry['features']])
for x in changed['features']:x[:,1]+=100
other=obj(changed,anchor,[cloud,cloud]);assert torch.equal(objects['token_membership'][:,0],other['token_membership'][:,0])
checked('actual_Object_forward_shapes_roles_sigmoid_and_no_future_features')
# Execute real Model.step: duplicate masks must be removed before MOTIP,
# then the online renderer must receive actual scene prefixes.
from streamid.model import Model
from streamid.explicit_identity import ExplicitIdentity
from types import MethodType
class DummyBackbone(torch.nn.Module):
    def reset(self):pass
class AnalyticRenderer:
    def __init__(self):self.counts=[]
    def __call__(self,gs,features,c2w,k):
        self.counts.append(gs.shape[1]);v=c2w.shape[1]
        masks=features.mean(1)[:,None,:,None,None].expand(-1,v,-1,2,2)
        return dict(masks=masks,alpha=torch.ones(1,v,1,2,2),rgb=torch.ones(1,v,3,2,2)*gs.shape[1]/10,depth=torch.ones(1,v,1,2,2))
actual=Model.__new__(Model);torch.nn.Module.__init__(actual);actual.c=csmall;actual.backbone=DummyBackbone();actual.identity=ExplicitIdentity(csmall,Identity(csmall).input_projection.state_dict());actual.renderer=AnalyticRenderer();
from streamid.verify_ome import decoder
from streamid.ome import ObjectMemoryExpansion
actual.reconstruction=decoder(csmall,'cpu');actual.ome=ObjectMemoryExpansion(csmall);actual.reset();actual.eval()
cl=torch.full((1,1,6,21),-10.);cl[0,0,0,2]=cl[0,0,1,2]=10
cl[0,0,2,20]=cl[0,0,3,20]=10;cl[0,0,4,0]=cl[0,0,5,1]=10
fixture=dict(object_tokens=torch.rand(1,1,6,32),class_logits=cl,gaussians=torch.zeros(1,1,2,23),
    gaussian_membership=torch.tensor([.8,.8,.1,.1,.1,.1]).reshape(1,1,1,6).repeat(1,1,2,1),
    geometry=dict(intrinsics=torch.eye(3).reshape(1,1,3,3),c2w=torch.eye(4).reshape(1,1,4,4)),
    query_support=[dict(stuff_indices=(4,5))],query_valid=torch.ones(1,1,6,dtype=torch.bool),tokens=torch.zeros(1,1,2,32))
fixture.update(color_tokens=torch.rand(1,1,2,32),anchors=torch.rand(1,1,2,3),anchor_radii=torch.full((1,1,2),.1))
fixture['gaussians']=actual.reconstruction.decode_tokens(fixture['tokens'][:,0],fixture['color_tokens'][:,0],fixture['anchors'][:,0],fixture['anchor_radii'][:,0])[:,None]
fixture['gaussian_membership']=fixture['gaussian_membership'].repeat_interleave(16,dim=2)
actual.forward=MethodType(lambda self,*args,**kwargs:fixture,actual)
a=actual.step(torch.zeros(1,3,4,4));b=actual.step(torch.zeros(1,3,4,4))
assert int(a['local_prediction']['kept'].sum())==int(b['local_prediction']['kept'].sum())==1
assert int(a['global_ids'][1])==int(b['global_ids'][1])==-1
assert all(int(v.sum())==1 for v in actual.memory.valid)
assert actual.renderer.counts==[32,32,32,64]
assert actual.identity.is_explicit and a['global_ids'][0]==b['global_ids'][0]==0
assert a['assignment_debug']['assigned_new']==1 and b['assignment_debug']['assigned_new']==0
assert b['ome_stats']['matched_tokens']>0 and b['ome_stats']['updated_history_tokens']>0
assert actual.scene()['num_tokens']==4
checked('actual_Model_step_explicit_ID_persists_and_routes_matched_OME_updates_after_A2_deduplication')
# Compile every changed module without generating pyc outside experiment.
for path in (R/'source').rglob('*.py'):compile(path.read_text(),str(path),'exec')
(R/'CPU_VALIDATION.json').write_text(json.dumps(dict(passed=True,checks=checks,GPU_forward_verified=False),indent=2)+'\n');print(json.dumps(checks,indent=2))
