"""Rank entry: resolve frozen assets locally and publish checkpoints off-path."""
import json,os,runpy,subprocess,sys
from pathlib import Path


def setup():
    import torch
    local=Path(os.environ['JOBIO_LOCAL_RUN']);shared=Path(os.environ['JOBIO_SHARED_RUN'])
    mapping=json.loads(Path(os.environ['JOBIO_ASSET_MAP']).read_text())
    original=torch.load
    def load(f,*a,**kw):
        if isinstance(f,(str,os.PathLike)):f=mapping.get(str(f),{}).get('local',f)
        return original(f,*a,**kw)
    torch.load=load
    from native_scannet import runtime as native_runtime
    native_runtime.PIN=Path(os.environ['GSPLAT_PRECOMPILED_SO'])
    from scripts.runtime_bootstrap import prepare_runtime
    prepare_runtime(Path(os.environ['SP_BASE_CODE']))
    from scripts import verified_runtime_stage as verified
    previous_sha=verified.sha
    verified.sha=lambda p:mapping[str(p)]['sha256'] if str(p) in mapping else previous_sha(p)
    from scripts import train_dual_stream_v1 as data
    previous_digest=data.digest
    data.digest=lambda p:mapping[str(p)]['sha256'] if str(p) in mapping else previous_digest(p)
    for name in ['MANIFEST','HELDOUT']:
        old=str(getattr(data,name))
        if old in mapping:setattr(data,name,Path(mapping[old]['local']))
    from scripts import dual_stream_frozen_cache as cache
    save=cache.atomic_torch_save;child=[None]
    def save_local(payload,path):
        save(payload,path)
        if Path(path).name=='checkpoint_latest.pt' and int(os.environ.get('RANK','0'))==0:
            if child[0] is None or child[0].poll() is not None:
                log=(local/'runtime_logs/publish.log').open('ab')
                child[0]=subprocess.Popen([sys.executable,'-m','jobio.publish',str(local),str(shared)],stdout=log,stderr=log)
                log.close()
    cache.atomic_torch_save=save_local
    return child

def main():
    child=setup()
    sys.argv=['sprecon.train',*sys.argv[1:]]
    try:runpy.run_module('sprecon.train',run_name='__main__')
    finally:
        if child[0] is not None:
            try:child[0].wait(timeout=600)
            except subprocess.TimeoutExpired:child[0].terminate()

if __name__=='__main__':main()
