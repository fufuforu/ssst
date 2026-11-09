"""Catch loss of QuerySplat's native positive-z seed and verify exact forward/gradient parity."""
from pathlib import Path
import sys,types
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.runtime_bootstrap import prepare_runtime
prepare_runtime(ROOT)
import torch
from torch import nn
from native_scannet.core import native
from tokengs.models.paper_baseline_ablation import NativeUnanchored

def main():
 torch.set_num_threads(4)
 head=native.PartialClipActivationHead(types.SimpleNamespace(num_gaussians_per_token=64,gaussian_scale_cap=.3,enc_embed_dim=8))
 fixture=types.SimpleNamespace(non_rgb_activation_head=head,opt=types.SimpleNamespace(gaussian_z_offset=1.))
 tokens=torch.randn(1,3,8,requires_grad=True)
 actual=NativeUnanchored._decode_partial_gaussians_at(fixture,tokens,None,None)
 expected=native.QuerySplat._decode_partial_gaussians(fixture,tokens)
 assert torch.equal(actual,expected)
 a=torch.autograd.grad(actual.square().sum(),(tokens,head.deconv.weight),retain_graph=True)
 b=torch.autograd.grad(expected.square().sum(),(tokens,head.deconv.weight))
 assert all(torch.equal(x,y) for x,y in zip(a,b))
 # Zero raw geometry is exactly where the old ablation wrongly left all centers at the camera origin.
 nn.init.zeros_(head.deconv.weight);nn.init.zeros_(head.deconv.bias)
 old=head(tokens).float();new=NativeUnanchored._decode_partial_gaussians_at(fixture,tokens,None,None)
 assert torch.equal(old[...,:3],torch.zeros_like(old[...,:3]))
 assert torch.equal(new[...,2],torch.ones_like(new[...,2]))
 assert bool((old[...,2]*.25<.015).all()) and bool((new[...,2]*.25>.015).all())
 assert torch.equal(old[...,3:],new[...,3:])
 print('PASSED native XYZ+z_offset=1 exact forward and gradient parity; zero raw z moves from clipped0 to native1; scale/rotation unchanged')
if __name__=='__main__':main()
