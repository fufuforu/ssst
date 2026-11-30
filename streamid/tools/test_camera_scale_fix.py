"""Calibration identity, bad-trajectory, mixed-precision and isolation tests."""
import importlib.util,json,sys
from pathlib import Path
import torch

root=Path(sys.argv[1]);spec=importlib.util.spec_from_file_location('fixed_cameras',root/'cameras_scale_fix.py')
cameras=importlib.util.module_from_spec(spec);spec.loader.exec_module(cameras)
fn=cameras.render_camera_gauge


def poses():
    x=torch.eye(4).repeat(4,1,1)
    x[:,:3,3]=torch.tensor([[0.,0,0],[1,0,0],[1,1,0],[2,1,1]])
    return x


def main():
    tests=[];gt=poses()
    rotation=torch.tensor([[0.,-1,0],[1,0,0],[0,0,1]])
    translation=torch.tensor([2.,-3,4]);pred=gt.clone()
    pred[:,:3,:3]=rotation@gt[:,:3,:3];pred[:,:3,3]=3*(gt[:,:3,3]@rotation.T)+translation
    out,r=fn(pred,gt,gt)
    torch.testing.assert_close(out,pred,atol=1e-6,rtol=1e-6);assert float(r['scale'])==3
    assert not r['context_pose_direction_inconsistent'];tests.append('exact positive Sim3 recovered, including nonidentity rotation/translation')
    # Training's ambient BF16 must not quantize the calibration or change eval.
    with torch.autocast('cpu',dtype=torch.bfloat16):amp,ar=fn(pred,gt,gt)
    torch.testing.assert_close(amp,out,rtol=0,atol=0);torch.testing.assert_close(ar['scale'],r['scale'],rtol=0,atol=0)
    tests.append('outer BF16 calibration identical to FP32 path')
    bad=gt.clone();bad[:,:3,3]=-2*gt[:,:3,3]
    converted,report=fn(bad,gt,gt)
    assert float(report['legacy_signed_ls_scale'])==-2 and float(report['scale'])==2
    assert float(report['context_trajectory_cosine'])==-1 and report['context_pose_direction_inconsistent']
    assert float(report['context_translation_relative_rmse'])>1
    assert torch.all(torch.det(converted[:,:3,:3])>0)
    tests.append('reversed trajectory: positive distance scale, proper rotation, large error explicitly recorded')
    perturbed=gt.clone();perturbed[:,:3,3]+=torch.tensor([40.,-10,20]);perturbed[1,:3,3]+=torch.tensor([1.,2.,3.])
    _,other=fn(pred,gt,perturbed)
    torch.testing.assert_close(other['scale'],r['scale']);torch.testing.assert_close(other['rotation'],r['rotation']);torch.testing.assert_close(other['translation'],r['translation'])
    tests.append('target-camera changes cannot affect calibration; signature has no target RGB/depth')
    try:fn(pred[:1],gt[:1],gt)
    except ValueError:pass
    else:raise AssertionError('single camera scale falsely accepted')
    stationary=gt.clone();stationary[:,:3,3]=0
    for a,b in [(pred,stationary),(stationary,gt)]:
        try:fn(a,b,gt)
        except ValueError as e:assert 'unobservable' in str(e)
        else:raise AssertionError('unobservable scale silently fabricated')
    tests.append('single/stationary GT and collapsed prediction remain explicit errors')
    nonfinite=pred.clone();nonfinite[2,0,3]=float('nan')
    try:fn(nonfinite,gt,gt)
    except ValueError as e:assert 'Nonfinite' in str(e)
    else:raise AssertionError('nonfinite camera accepted')
    tests.append('nonfinite inputs fail explicitly')
    saved=root/'CAMERA_INPUTS.json'
    if saved.exists():
        inputs={key:torch.tensor(value,dtype=torch.float32) for key,value in json.loads(saved.read_text()).items()}
        target,info=fn(inputs['pred_context'],inputs['gt_context'],inputs['gt_render'])
        with torch.autocast('cpu',dtype=torch.bfloat16):target_amp,info_amp=fn(inputs['pred_context'],inputs['gt_context'],inputs['gt_render'])
        torch.testing.assert_close(target,target_amp,atol=0,rtol=0)
        assert torch.isfinite(target).all() and info['scale']>0
        tests.append('real failed scene0567_00 CPU frozen-model outputs calibrate in FP32 and BF16')
        real={k:float(v) if torch.is_tensor(v) and v.numel()==1 else v for k,v in info.items() if k not in ('rotation','translation')}
    else:raise RuntimeError('Real frozen-model reproduction not ready; refusing to claim regression fixed')
    result=dict(status='PASSED',tests=tests,real_scene_report=real)
    (root/'CAMERA_FIX_CPU_TESTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
