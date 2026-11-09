"""Exercise the complete transplanted core forward, including model_input and all layers."""
from pathlib import Path
import sys,ast,inspect,builtins,types
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.runtime_bootstrap import prepare_runtime
prepare_runtime(ROOT)
import torch
from torch import nn
from tokengs.models import paper_baseline_ablation as module
from tokengs.models.dynamic_panoptic_controller import DynamicPanopticController

def check_globals(fn):
 import textwrap
 tree=ast.parse(textwrap.dedent(inspect.getsource(fn)))
 local={x.id for x in ast.walk(tree) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store)}|{x.arg for x in ast.walk(tree) if isinstance(x,ast.arg)}
 loaded={x.id for x in ast.walk(tree) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load)}
 missing=loaded-local-set(fn.__globals__)-set(dir(builtins))
 assert not missing,(fn.__qualname__,missing)

class Reconstruction(nn.Module):
 def __init__(self,core):
  super().__init__();object.__setattr__(self,'owner',core)
  self.opt=types.SimpleNamespace(num_gs_tokens=1024);self.vggt_encoder=types.SimpleNamespace(row=None)
  self.raw=nn.Parameter(torch.randn(1,1024,8));self.geo=nn.Parameter(torch.ones(1,65536,86))
  self.anchor_reads={}
 def forward_gaussians(self,inputs):
  assert inputs is not None
  self.owner.read_states={l:self.raw.detach() for l in module.READ_LAYERS}
  self.anchor_reads={l:(torch.zeros(1,1024,3),torch.ones(1,1024)) for l in module.READ_LAYERS}
  return self.geo
 def _decode_partial_gaussians_at(self,raw,mu,radii):
  x=torch.zeros(1,65536,10);x[...,0]=torch.linspace(-1,1,65536);x[...,2]=1;x[...,3:6]=.1
  return x
class FakePanoptic(nn.Module):
 def __init__(self):
  super().__init__();self.stuff_seed=nn.Parameter(torch.randn(2,256));self.stuff_ln=nn.Identity();self.ln_mask_a=nn.Identity();self.W_mask_a=nn.Identity();self.W_res=nn.Linear(256,256)
  self.layers={f'L{l}':self.semantic for l in module.READ_LAYERS}
  real=DynamicPanopticController();self.child_index_embedding=real.child_index_embedding;self.child_mlp=real.child_mlp
 def encode_token(self,h,mu,radii,ell):return h
 def semantic(self,h,a,mu,q,c,s,ell,image,mask_embedder,f,zero):
  return dict(q=q+image.mean(1,keepdim=True)*.01,c=c,s=s,anchor_embedding=a,f_anchor=f)
 def gaussian_child_features(self,a,f,g,mu,radii):return DynamicPanopticController.gaussian_child_features(self,a,f,g,mu,radii)
 def classify(self,q):
  logits=q[:,:-2,:19]
  return dict(thing_logits19=logits,p_class=logits.softmax(-1))
def main():
 torch.set_num_threads(4);check_globals(module.AblationCore.forward);check_globals(module.AblationCore.prepare_memory)
 original_lift=module.lift_features
 def lift(grid,g,*args):
  value=grid.mean((1,3,4))[:,None].expand(1,g.shape[1],256)
  return value,torch.ones(1,g.shape[1],1)*.5,None
 module.lift_features=lift
 try:
  for mode in ['full']:
   core=module.AblationCore.__new__(module.AblationCore);nn.Module.__init__(core);core.ablation=mode
   core.reconstruction=Reconstruction(core);core.native_to_baseline=nn.Linear(8,256);core.panoptic=FakePanoptic()
   q=torch.randn(1,3,256,requires_grad=True)
   under=dict(query=q,centers=torch.randn(1,3,3),radii=torch.ones(1,3))
   core.initializer=types.SimpleNamespace(understanding=lambda cloud:under)
   core.semantic_memory=types.SimpleNamespace(mask_embedder=nn.Identity())
   row=dict(rgb=torch.zeros(1,2,3,256,256),cam_view=torch.eye(4)[None,None].expand(1,2,4,4),intrinsics=torch.tensor([256.,256.,128.,128.])[None,None].expand(1,2,4))
   mem=dict(fm=torch.randn(1,2,256,32,32),native=row,renderer=None,decoder=None,anchor_seed=dict(mu=torch.zeros(1,1024,3),radius=torch.ones(1,1024),indices=torch.arange(1024)[None]))
   out=core({},mem)
   assert out['gaussians'].shape==(1,65536,86)
   assert out['gaussian_membership'].shape==(1,65536,5) and out['num_thing_queries']==3
   assert len(out['states'])==4 and torch.isfinite(out['gaussian_mask_logits']).all()
   if mode=='anchor_membership':
    x=out['gaussian_membership'].reshape(1,1024,64,5);assert torch.equal(x,x[:,:,:1].expand_as(x))
   loss=out['gaussian_mask_logits'].mean()+out['thing_logits19'].mean();loss.backward()
   assert core.native_to_baseline[1].grad is not None if isinstance(core.native_to_baseline,nn.Sequential) else core.native_to_baseline.weight.grad is not None
   assert core.panoptic.child_mlp[-1].weight.grad is not None and core.panoptic.child_mlp[-1].weight.grad.abs().sum()>0
   assert core.reconstruction.raw.grad is None and core.reconstruction.geo.grad is None
   print('COMPLETE_CORE_FORWARD_BACKWARD_PASSED',mode,flush=True)
   del loss,out,core,mem
 finally:module.lift_features=original_lift
 print('ALL_GLOBAL_DEPENDENCIES_AND_FULL_CORE_PATHS_PASSED',flush=True)
if __name__=='__main__':main()
