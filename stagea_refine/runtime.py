"""Frozen A2 loader and Context-only observation construction."""
import sys
import torch
from stagea_refine.common import *
from stagea_refine.network import Refiner,observation_maps,conditions

def setup(views=4):
 code=ORIGINAL/'model_code';sys.path.insert(0,str(code))
 from scripts.runtime_bootstrap import prepare_runtime
 prepare_runtime(code)
 from native_scannet.runtime import renderer
 renderer()
 from tokengs.options import config_defaults
 return config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=views)

def load_base(opt,device):
 from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted
 from tokengs.models.unified_superpoints import UnifiedQueryConfig
 from sprecon.budget_variant import install,native_options
 from sprecon.sam_cache_parity import install_caches
 from scripts.native_joint4_support import task_state
 cfg=read(BASE/'B1/configuration.json');torch.manual_seed(42)
 saved=torch.load(CHECKPOINT,map_location='cpu',weights_only=False,mmap=True)
 assert saved['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
 model=AnchorQPInstTokAdapted(opt,config=UnifiedQueryConfig(**saved['meta']['config']),scene_scale_head=False,adaptation_config=cfg,native_options=native_options(cfg)).to(device);install(model,cfg)
 tensors=task_state(model);assert tensors.keys()==saved['model'].keys()
 with torch.no_grad():
  for n,v in tensors.items():assert v.shape==saved['model'][n].shape;v.copy_(saved['model'][n])
 del saved;model.eval().requires_grad_(False);model._anchor_smoke=False;model._anchor_diagnostic_config=cfg
 install_caches(model,cfg['readonly_frozen_cache'])
 return model

def make_refiner(understanding,device):
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(20261124);refiner=Refiner(understanding)
 return refiner.to(device)

@torch.no_grad()
def inputs(base,rgb,k):
 assert rgb.shape[1]==k.shape[1]==2
 pred=base.generate_unposed(rgb,k)
 return pred,prepared(base,pred,rgb,k)

@torch.no_grad()
def prepared(base,pred,rgb,k):
 g=pred['gaussians'].detach();c2w=pred['predicted_context_c2w'].detach();cam=torch.linalg.inv(c2w).transpose(-1,-2)
 render=base.metric_gs.render(g,cam,g.new_zeros(3),k)
 maps,depth,alpha=observation_maps(rgb,render,c2w,k)
 args=(g,maps,cam,k.detach(),depth,alpha,conditions(pred))
 assert all(torch.isfinite(t).all() for t in args[:-1])
 return args

def clear(base):
 base.core.reconstruction.anchor_seed=None;base.core.reconstruction.anchor_final=None

def attach(model,arm):
 arm=Path(arm);done=read(arm/'refiner_train/COMPLETE.json');assert done['status']=='PASSED' and done['updates']==1043 and done['base_parameter_updates']==0
 saved=torch.load(arm/'refiner_train/checkpoint_final.pt',map_location='cpu',weights_only=False);assert saved['source_checkpoint_sha256']==CHECKPOINT_SHA and saved['updates']==1043 and saved['understanding']==(arm.name=='R2')
 refine=make_refiner(saved['understanding'],next(model.parameters()).device);refine.load_state_dict(saved['refiner'],strict=True);refine.eval().requires_grad_(False);model.add_module('one_step_refiner',refine)
 original=model.generate_unposed
 def generate(rgb,k):
  pred=original(rgb,k);args=prepared(model,pred,rgb,k);g,stats=refine(*args);pred['gaussians']=g;pred['refine_stats']=stats
  assert g.shape==(1,65536,23) and torch.isfinite(g).all()
  return pred
 model.generate_unposed=generate
