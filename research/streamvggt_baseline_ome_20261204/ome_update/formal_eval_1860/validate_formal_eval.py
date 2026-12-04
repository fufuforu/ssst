import ast,json,sys,hashlib,importlib.util,tempfile,concurrent.futures,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'source'),str(ROOT)]
from data_adapter import read_sample
from streamid.config import Config
from streamid.cameras import render_camera_gauge
import evaluate_streamvgg as evaluator

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
torch.set_num_threads(2)
reference=Path('/space/mawb/streamvgg_88791_siu3r2view_eval_20261202_v1')
for name in ['selected_metrics.py','rgb_metrics.py','data_adapter.py']:
 assert sha(ROOT/name)==sha(reference/name),name
# The complete rendering function and context-only camera transform are frozen
# to the previously accepted 1860-window evaluator, not a new approximation.
def function(path,name):
 tree=ast.parse(path.read_text());return ast.dump(next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name),include_attributes=False)
assert function(ROOT/'evaluate_streamvgg.py','render_sample')==function(reference/'evaluate_streamvgg.py','render_sample')
assert function(ROOT/'source/streamid/cameras.py','render_camera_gauge')==function(reference/'source/streamid/cameras.py','render_camera_gauge')
rows=json.loads((ROOT/'protocol/val_pair.json').read_text());assert len(rows)==1860
assert sha(ROOT/'protocol/val_pair.json')==sha(reference/'protocol/val_pair.json')
audits={};needed=set()
for row in rows:
 scan=row['scan'];assert len(row['target_ids'])==6 and len(set(row['target_ids']))==6
 assert len(row['context_ids'])==2 and row['context_ids']==sorted(row['context_ids'])
 assert set(row['context_ids']).issubset(row['target_ids'])
 if scan not in audits:audits[scan]=json.loads((ROOT/'data_audit'/f'{scan}.json').read_text())
 needed.add((scan,'intrinsic.txt'))
 for frame in row['target_ids']:
  for folder,suffix in [('color','jpg'),('panoptic','png'),('extrinsic','txt')]:needed.add((scan,f'{folder}/{frame}.{suffix}'))
def check_file(item):
 scan,name=item;path=ROOT/'dataset_snapshot/val'/scan/name;st=path.stat();expected=audits[scan]['files'][name]
 assert st.st_size==expected['size'] and st.st_mtime_ns==expected['mtime_ns'],str(path)
 return 1
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:checked=sum(executor.map(check_file,sorted(needed)))
# Every input baseline must remain observable for the exact native camera gauge.
pose_cache={}
for row in rows:
 for frame in row['context_ids']:
  key=(row['scan'],frame)
  if key not in pose_cache:pose_cache[key]=np.loadtxt(ROOT/'dataset_snapshot/val'/row['scan']/'extrinsic'/f'{frame}.txt')
baselines=[]
for row in rows:
 a,b=[pose_cache[(row['scan'],f)] for f in row['context_ids']]
 distance=float(np.linalg.norm(a[:3,3]-b[:3,3])*.15);assert distance>1e-6;baselines.append(distance)
for index in [0,63,470,930,1859]:
 sample=read_sample(index);assert sample['RGB'].shape==(6,3,256,256)
 gt=sample['GT_c2w'];ctx=sample['context_positions'];mapped,gauge=render_camera_gauge(gt[ctx],gt[ctx],gt)
 assert torch.allclose(mapped,gt,atol=1e-5) and abs(float(gauge['scale'])-1)<1e-5
# Exercise the real render adapter: model receives exactly two ordered Context
# RGB tensors, and six cameras/K are passed to the renderer, with no GT IDs.
sample=read_sample(0)
class FakeModel:
 def __init__(self):
  self.c=SimpleNamespace(image_size=256,backbone_size=256,id_slots=4,mask_threshold=.5)
  self.memory=SimpleNamespace(used={0},consensus=lambda word:torch.nn.functional.one_hot(torch.tensor(2),20).float())
 def reset(self):self.calls=[];self.rendered=None
 def step(self,image):
  j=sample['context_positions'][len(self.calls)];self.calls.append(image.clone())
  pose=sample['GT_c2w'][j].clone();pose[:3,3]*=2
  k=sample['GT_K'].clone();k[:2]*=1.1
  return dict(geometry=dict(c2w=pose[None,None],intrinsics=k[None,None]))
 def scene(self):return dict(gaussians=torch.zeros(1,2,23),channels=torch.zeros(1,2,7))
 def renderer(self,gs,channels,cameras,k):
  self.rendered=(cameras,k);masks=torch.zeros(1,6,7,4,4);masks[:,:,0]=1
  return dict(rgb=torch.zeros(1,6,3,4,4),masks=masks)
fake=FakeModel();rgb,sem,ids,details=evaluator.render_sample(fake,sample,'cpu')
assert len(fake.calls)==2 and all(torch.equal(x,sample['RGB'][j:j+1]) for x,j in zip(fake.calls,sample['context_positions']))
assert rgb.shape[0]==6 and sem.shape==(6,4,4) and np.all(sem==3) and np.all(ids==1)
assert fake.rendered[0].shape==(1,6,4,4) and details['uses_GT_IDs_for_prediction'] is False
# Test the adapted final-checkpoint loader with a small real nn.Module: both
# baseline/OME schemas, strict missing-key handling, and final-step gates.
real_root=evaluator.ROOT;real_config=evaluator.Config;real_backbone=evaluator.DistilledStreamVGGT;real_model=evaluator.Model
class TinyBackbone(nn.Module):
 def __init__(self,*args,**kwargs):
  super().__init__();self.teacher=nn.Linear(2,2);self.student_camera=nn.Linear(2,2);self.student_depth=nn.Linear(2,2)
class TinyModel(nn.Module):
 def __init__(self,c,backbone):
  super().__init__();self.backbone=backbone;self.reconstruction=nn.Linear(2,2);self.objects=nn.Linear(2,2);self.identity=nn.Linear(2,2)
  if hasattr(c,'ome_mode'):self.ome=nn.Linear(2,2)
class TinyConfig:
 def __init__(self,**kwargs):self.__dict__.update(kwargs)
try:
 with tempfile.TemporaryDirectory(prefix='loader_contract_',dir=str(ROOT/'runtime')) as directory:
  p=Path(directory);train=p/'training';(train/'run/checkpoints/final').mkdir(parents=True)
  c=dict(context_views=2,geometry_source='depth_unprojected',isolate_understanding=True,backbone_size=518,image_size=256)
  settings=dict(training_root=str(train),training_job=1,variant='baseline')
  def write(name,value):path=p/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
  write('CONFIG.json',settings);write('OFFICIAL_WEIGHTS.json',dict(path='unused',sha256='pin'))
  write('training/run/COMPLETE.json',dict(status='COMPLETED',updates=4172,world=8));write('training/run/VALIDATION.json',dict(clips=1625))
  write('training/run/CHECKPOINT.json',dict(step=4172,epoch=4,offset=0,world=8,directory=str(train/'run/checkpoints/final')))
  evaluator.ROOT=p;evaluator.Config=TinyConfig;evaluator.DistilledStreamVGGT=TinyBackbone;evaluator.Model=TinyModel
  for mode in ['baseline','ome_update']:
   settings['variant']=mode;write('CONFIG.json',settings)
   config=dict(c)
   if mode=='ome_update':config['ome_mode']='update'
   model=TinyModel(TinyConfig(**config),TinyBackbone());state={k:v for k,v in model.state_dict().items() if not k.startswith('backbone.teacher.')}
   saved=dict(model=state,step=4172,epoch=4,offset=0,world=8,budget=4172,official_sha256='pin',config=config)
   checkpoint=train/'run/checkpoints/final/model.pt';torch.save(saved,checkpoint)
   loaded,report=evaluator.load_model('cpu');assert report['passed'] and report['task_step']==4172
   broken=dict(saved,model=dict(state));broken['model'].pop(next(iter(state)));torch.save(broken,checkpoint)
   try:evaluator.load_model('cpu');raise RuntimeError('Missing task key was silently accepted')
   except AssertionError:pass
   torch.save(dict(saved,step=4000),checkpoint)
   try:evaluator.load_model('cpu');raise RuntimeError('Partial checkpoint accepted as final')
   except AssertionError:pass
finally:
 evaluator.ROOT=real_root;evaluator.Config=real_config;evaluator.DistilledStreamVGGT=real_backbone;evaluator.Model=real_model
for p in ROOT.rglob('*.py'):ast.parse(p.read_text())
report=dict(passed=True,windows=1860,checked_unique_input_stats=checked,context_baseline_min=min(baselines),rank_counts=[len(range(i,1860,8)) for i in range(8)],checks=['metric_and_RGB_sources_identical_to_88932','render_function_AST_identical','camera_transform_AST_identical','all1860_input_metadata_and_nondegenerate_baselines','five_real_sample_decodes','native_gauge_identity','only_two_Context_RGB_enter_model_and_six_views_rendered','real_panoptic_global_ID_adapter','baseline_and_OME_strict_loader_contracts','partial_checkpoint_and_missing_keys_rejected','all_source_syntax'],actual_final_weights_available=False,GPU_forward_verified=False)
(ROOT/'CPU_FORMAL_EVAL_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
