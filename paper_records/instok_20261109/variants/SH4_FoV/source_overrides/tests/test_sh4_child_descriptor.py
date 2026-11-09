"""Real child descriptor: reproduce GS86 failure, preserve SH1/RGB outputs and gradients."""
from pathlib import Path
import sys,json,importlib.util
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.runtime_bootstrap import prepare_runtime
prepare_runtime(ROOT)
import torch
from torch import nn
from tokengs.models.dynamic_panoptic_controller import DynamicPanopticController

def main():
    torch.set_num_threads(4);torch.manual_seed(197)
    cfg=json.loads((ROOT.parent/'official/configuration.json').read_text())
    path=Path(cfg['replaces'])/'code/tokengs/models/dynamic_panoptic_controller.py'
    spec=importlib.util.spec_from_file_location('old_child_descriptor',path);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    model=DynamicPanopticController()
    # Exercise a learned, nonzero child residual, not its initially zero last layer.
    with torch.no_grad():nn.init.normal_(model.child_mlp[-1].weight,std=.02);nn.init.normal_(model.child_mlp[-1].bias,std=.01)
    a=torch.randn(1,2,256);f=torch.randn(1,2,256);mu=torch.randn(1,2,3)*.05;r=torch.tensor([[.12,.2]])
    g=torch.randn(1,128,86)*.1;g[...,:3]=mu.repeat_interleave(64,1)+torch.randn(1,128,3)*.02
    g[...,3]=g[...,3].sigmoid();g[...,4:7]=torch.rand(1,128,3)*.03+.01
    g[...,7:11]=torch.nn.functional.normalize(g[...,7:11],dim=-1)
    try:old.DynamicPanopticController.gaussian_child_features(model,a,f,g,mu,r)
    except ValueError:pass
    else:raise AssertionError('Regression must reproduce the original GS86 rejection')
    sh1=g[...,:23].clone();rgb=torch.cat((g[...,:11],g[...,11:14]*.28209479177387814+.5),-1)
    parameters=[model.child_index_embedding.weight,*model.child_mlp.parameters()]
    def run(fn,gs):
        inputs=[x.detach().clone().requires_grad_(True) for x in (a,f,gs,mu,r)]
        feature,residual=fn(model,*inputs);assert feature.shape==(1,128,256) and residual.shape==(1,2,64,256)
        ramp=torch.linspace(.1,1,feature.numel()).reshape_as(feature)
        loss=(feature*ramp).mean()+residual.square().mean()*.03
        grads=torch.autograd.grad(loss,inputs+parameters)
        assert all(torch.isfinite(v).all() for v in [feature,residual,*grads])
        return feature.detach(),residual.detach(),grads
    fixed=DynamicPanopticController.gaussian_child_features
    baseline=run(old.DynamicPanopticController.gaussian_child_features,sh1)
    same=run(fixed,sh1);high=run(fixed,g);explicit=run(fixed,rgb)
    for output in [same,high,explicit]:
        torch.testing.assert_close(output[0],baseline[0],rtol=0,atol=0);torch.testing.assert_close(output[1],baseline[1],rtol=0,atol=0)
    for index in [0,1,3,4,*range(5,len(baseline[2]))]:
        for output in [same,high,explicit]:torch.testing.assert_close(output[2][index],baseline[2][index],rtol=0,atol=0)
    torch.testing.assert_close(high[2][2][...,:23],baseline[2][2],rtol=0,atol=0)
    assert high[2][2][...,14:].eq(0).all(),'Descriptor must ignore all non-DC SH coefficients'
    torch.testing.assert_close(high[2][2][...,:11],explicit[2][2][...,:11],rtol=0,atol=0)
    torch.testing.assert_close(high[2][2][...,11:14],explicit[2][2][...,11:14]*.28209479177387814,rtol=0,atol=0)
    assert high[2][2][...,11:14].abs().sum()>0 and high[2][-1].abs().sum()>0
    try:fixed(model,a,f,g[:,:127],mu,r)
    except ValueError:pass
    else:raise AssertionError('64 children assertion was weakened')
    (ROOT.parent/'DESCRIPTOR_PREFLIGHT.json').write_text(json.dumps(dict(status='PASSED',original_GS86_failure_reproduced=True,real_DynamicPanopticController_method_used=True,nonzero_child_residual_exercised=True,SH1_baseline_outputs_and_gradients_bitwise_equal=True,SH4_and_explicit_RGB_outputs_equal=True,SH4_uses_same_DC_and_geometry=True,nonDC_SH_descriptor_gradients_zero=True,descriptor_parameter_gradients_nonzero=True,children_per_anchor_assertion_preserved=True,GPU_compute_used=False),indent=2)+'\n')
    print('REAL_CHILD_DESCRIPTOR_OUTPUT_AND_GRADIENT_REGRESSION_PASSED',flush=True)
if __name__=='__main__':main()
