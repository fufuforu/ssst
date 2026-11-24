"""CPU validation of actual source/checkpoint contracts and full production dimensions."""
import argparse,json,os,sys,time
from pathlib import Path
import torch
from rcgg.model import Conditioning,DEFAULTS
from rcgg.prepare import BASE,read,write,PY

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);run=p.parse_args().run
    cfg=read(run/'B1/configuration.json');old=read(BASE/'B1/configuration.json')
    controls=['seed','source_checkpoint','source_sha256','options','config','manifest_sha256','heldout_sha256','cohort_sha256','dataset_snapshot_sha256','epochs','updates','global_batch','world_size','pre_adaptation','physical_render','camera_protocol','smoke_offsets','native_objective','optimizer','gradient_isolation','geometry_initialization']
    assert all(cfg[k]==old[k] for k in controls)
    saved=torch.load(cfg['source_checkpoint'],map_location='cpu',mmap=True,weights_only=False)
    assert saved['progress']['full_updates']==0 and not saved['optimizer']['state']
    del saved
    code=BASE/'model_code';sys.path.insert(0,str(code));os.environ['SP_BASE_CODE']=str(code)
    from scripts.runtime_bootstrap import prepare_runtime
    prepare_runtime(code)
    from native_scannet.core import build_model,options
    with torch.device('meta'):native=build_model(options().evolve(num_gs_tokens=4096,num_gaussians_per_token=16))
    assert native.gs_tokens.shape==(4096,2048) and native.non_rgb_activation_head.deconv.weight.shape==(160,2048) and native.post_rgb_delta_head.weight.shape==(208,2048)
    scale_shift=native.non_rgb_activation_head.scale_shift;scale_cap=native.non_rgb_activation_head.scale_cap
    del native
    torch.manual_seed(42);torch.set_num_threads(4)
    m=Conditioning(2048,16,DEFAULTS).to(torch.device('cpu'));m.scale_shift=scale_shift;m.scale_cap=scale_cap
    tokens=torch.randn(1,4096,2048);raw=torch.randn(1,4096,16,10)*.1;mu=torch.randn(1,4096,3);radius=torch.ones(1,4096)*.2
    xyz=(mu[:,:,None]+radius[:,:,None,None]*raw[...,:3]).reshape(1,65536,3)
    alpha=torch.randn(1,65536,1);rot=torch.nn.functional.normalize(raw[...,6:10].reshape(1,65536,4),dim=-1)
    scale=torch.exp((raw[...,3:6].reshape(1,65536,3)-scale_shift).clamp(max=__import__('math').log(scale_cap)))
    base=torch.cat((xyz,torch.sigmoid(alpha-2),scale,rot,torch.randn(1,65536,12)),-1)
    omega=dict(points=torch.randn(1,2,64,64,3)/4,confidence=torch.ones(1,2,1,64,64)*2,depth=torch.ones(1,2,1,64,64))
    with torch.no_grad():
        t=time.perf_counter();out=m(base,tokens,raw,alpha,mu,radius,omega);seconds=time.perf_counter()-t
    assert torch.equal(out,base) and out.shape==(1,65536,23)
    s=m.last[0];assert torch.allclose(s['weights'].sum(-1),torch.ones(len(s['weights'])),atol=1e-6)
    assert s['indices'].min()>=0 and s['indices'].max()<65536
    from rcgg.audit import summarize
    result=dict(status='CPU_PASSED_GPU_PENDING',controls={k:True for k in controls},source_updates=0,source_optimizer_empty=True,exact_full_shape_zero_head_identity=True,shape=list(out.shape),added_parameters=sum(p.numel() for p in m.parameters()),full_shape_cpu_seconds=seconds,synthetic_assignment=summarize(s),GPU_render_identity='PENDING',GPU_smoke='PENDING')
    # Actual baseline anchor radii, same preselected windows as the formal diagnostics.
    radii=[]
    for p in sorted((run.parent/'stage_a_export_recovery_20261124_v1/A2/B1/siu3r/evaluation/stage_a_states').glob('*.pt')):
        state=torch.load(p,map_location='cpu',weights_only=False);radii.append(state['anchor_seed']['radius'].flatten())
    if radii:
        from rcgg.audit import stats
        result['baseline_anchor_radius_internal']=stats(torch.cat(radii));result['radius_windows']=len(radii)
    write(run/'reports/CPU_PREFLIGHT.json',result);print(json.dumps(result))
if __name__=='__main__':main()
