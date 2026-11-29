"""Run the authorized short screen and selected two-step joint preflight."""
import gc,json,os,subprocess,sys,time,traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def env(variant,device=None):
    result=os.environ.copy();result['SCREEN_VARIANT']=variant;result['PYTHONPATH']=f'{ROOT}:{ROOT}/variants/{variant}:/space/mawb/.tb_deps'
    if device is not None:result['CUDA_VISIBLE_DEVICES']=device
    for key in ['RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT']:result.pop(key,None)
    return result


def main():
    if (ROOT/'STARTED.json').exists():raise RuntimeError('Refuse to replay an existing experiment')
    (ROOT/'STARTED.json').write_text(json.dumps(dict(job_id=os.getenv('SLURM_JOB_ID'),stage='cache',formal=False),indent=2)+'\n')
    for seed in [42,43]:
        rows=[json.loads((ROOT/'reports'/f'CPU_INITIALIZATION_{v}.json').read_text()) for v in ['b2','v3']]
        assert len({next(x['proposal_local_sha256'] for x in row if x['seed']==seed) for row in rows})==1
    if (ROOT/'cache/REUSED_FROM.json').exists():
        assert json.loads((ROOT/'cache/COMPLETE.json').read_text())['status']=='PASSED'
        assert len(list((ROOT/'cache').glob('train_*.pt')))==64
        assert len(list((ROOT/'cache').glob('val_*.pt')))==24
    else:
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=8','-m','screen.cache'],env=env('b2'),check=True)
    receipts=[json.loads((ROOT/'cache'/f'COMPLETE_rank{i}.json').read_text()) for i in range(8)]
    assert all(r['status']=='PASSED' for r in receipts)
    assert all(r['native_first_frame_parity'] for r in receipts)
    assert sum(len(r['windows']) for r in receipts)==88
    assert len({r['A2']['sha256'] for r in receipts})==1
    (ROOT/'cache/COMPLETE.json').write_text(json.dumps(dict(status='PASSED',windows=88,shared_by_all_variants=True,
        A2_source_sha256=receipts[0]['A2']['sha256'],GT_generation_inputs=False),indent=2)+'\n')
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7').split(',');assert len(devices)==8
    children=[]
    for rank,(variant,seed) in enumerate((v,s) for v in ['b2','v3','v4'] for s in [42,43]):
        stream=(ROOT/'logs'/f'{variant}_seed{seed}.log').open('xb')
        child=subprocess.Popen([sys.executable,'-m','screen.train','--variant',variant,'--seed',str(seed)],
            env=env(variant,devices[rank]),stdout=stream,stderr=subprocess.STDOUT)
        children.append((variant,seed,child,stream))
    failed=[]
    for variant,seed,child,stream in children:
        code=child.wait();stream.close()
        if code:failed.append(dict(variant=variant,seed=seed,exit_code=code))
    if failed:
        (ROOT/'reports/SCREEN_FAILED.json').write_text(json.dumps(failed,indent=2)+'\n')
        raise RuntimeError('Screen arm failed; no candidate promoted and no joint training submitted')
    # The selection module imports no b2 variant. Each joint worker receives
    # the candidate's package path in a fresh process.
    from .select import choose
    selection=choose()
    subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=8','-m','screen.joint'],
        env=env(selection['candidate']),check=True)
    result=json.loads((ROOT/'joint_preflight/COMPLETE.json').read_text());assert result['status']=='PASSED'
    (ROOT/'COMPLETE.json').write_text(json.dumps(dict(status='PASSED',screen_arms=6,screen_updates_per_arm=128,
        selection=selection,joint_preflight_updates=2,formal_training_submitted=False),indent=2)+'\n')


if __name__=='__main__':
    try:main()
    except Exception:
        (ROOT/'FAILED.json').write_text(json.dumps(dict(status='FAILED',traceback=traceback.format_exc(),formal_training_submitted=False),indent=2)+'\n')
        raise
