"""Deployable frozen a8 Token+GS regressor; inputs never include GT labels/poses."""
import torch
from scripts.gs_quality_core import GSQualityHead,geometry_features,SOURCE_SHA,FEATURE_NAMES
@torch.no_grad()
def bounded_features(pred):
 parts=[];n=pred['num_thing_queries']
 for start in range(0,n,8):
  stop=min(n,start+8);p=dict(pred,num_thing_queries=stop-start)
  p['gaussian_membership']=pred['gaussian_membership'][:,:,start:stop]
  p['region_mass']=pred['region_mass'][:,:,start:stop]
  parts.append(geometry_features(p))
 return torch.cat(parts)
class FrozenInstTokQuality:
 def __init__(self,checkpoint,device):
  saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
  assert saved['arm']=='C' and saved['source_sha256']==SOURCE_SHA and saved['features']==FEATURE_NAMES
  self.head=GSQualityHead('C').to(device).eval().requires_grad_(False);self.head.load_state_dict(saved['head'],strict=True)
  self.mean=saved['mean'].to(device);self.std=saved['std'].to(device)
 @torch.no_grad()
 def scores(self,generated):
  geo=((bounded_features(generated)-self.mean)/self.std).clamp(-10,10)
  return self.head(generated['unified_query'][0],geo)
 @staticmethod
 def calibrate(rendered,score):
  p=rendered['p_class'][0];keep=rendered['instance_eligible']&(p.argmax(-1)!=18)&(p[:,:18].max(-1).values>=.05)
  factor=torch.ones_like(score)
  if keep.any():factor[keep]=(score[keep]/score[keep].mean().clamp_min(1e-6)).clamp(.5,2).pow(.25)
  return dict(rendered,semantic_quality_factor=factor),score
