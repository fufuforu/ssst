# SPDX-License-Identifier: Apache-2.0
"""A2 single-frame candidate source audit using synthetic features/geometry, not a GPU quality claim."""
import json,os,sys,time
from pathlib import Path
import torch
from torch import nn

BASE=Path('/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/A2')
os.environ['SP_BASE_CODE']=str(BASE/'model_code')
sys.path.insert(0,str(BASE/'source'));sys.path.insert(0,str(BASE/'model_code'))
from scripts.runtime_bootstrap import prepare_runtime
prepare_runtime(BASE/'model_code')
from b2.config import Config
from b2.candidates import CandidateInitializer
from tokengs.models.unified_superpoints import UnifiedQueryConfig
from sprecon.model import SpatialInitializer

c=Config();cfg=json.loads((BASE/'B1/configuration.json').read_text())['config']
cfg.update(point_grid=c.point_grid,max_points=c.max_points,point_voxel=c.point_voxel)
sp=SpatialInitializer(UnifiedQueryConfig(**cfg),2048,budget=4096)
initializer=CandidateInitializer(c,sp,nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,2048)))
image=torch.rand(1,3,256,256)
y,x=torch.meshgrid(torch.arange(256)+.5,torch.arange(256)+.5,indexing='ij')
points=torch.stack(((x-128)*.15/256,(y-128)*.15/256,torch.ones_like(x)*.15),-1)[None]
tap=torch.randn(1,1,1024,2048)
encoded=dict(confidence=torch.ones(1,1,256,256),semantic_features=torch.randn(1,256,128,128),
             masks=[torch.ones(256,256,dtype=torch.bool)],taps=[tap,tap,tap,tap])
frame=torch.randn(1,1024,256)
start=time.perf_counter()
spatial,source=initializer(image,encoded,frame,points,torch.ones(1,1,256,256)*.15)
assert source.unique().numel()==4096
assert torch.unique(spatial.anchor_centers[0],dim=0).shape[0]==4096
spatial.latent_tokens.square().mean().backward()
assert initializer.to_latent[1].weight.grad.abs().sum()>0
print(json.dumps(dict(status='PASSED_SYNTHETIC_CPU_INITIALIZER',candidate_tokens=spatial.latent_tokens.shape[1],
      unique_source_pixels=source.unique().numel(),unique_centers=torch.unique(spatial.anchor_centers[0],dim=0).shape[0],
      allocation=sp.last,seconds=time.perf_counter()-start,real_Omega_input_tested=False)),flush=True)
