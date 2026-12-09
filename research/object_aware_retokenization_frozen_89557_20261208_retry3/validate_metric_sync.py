from pathlib import Path
import os,sys,json,datetime,statistics,subprocess
import torch
import torch.distributed as dist
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'source'))
from streamid.formal_train import aggregate

def worker():
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    backend=os.environ.get('METRIC_TEST_BACKEND','gloo')
    if backend=='nccl':torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group(backend,timeout=datetime.timedelta(minutes=3))
    try:
        rows=[json.loads((R/'reference/FAILED_R2_90041'/f'STEP_1_rank{k}.json').read_text())['metrics'] for k in range(8)]
        # Reproduce the exact schemas which hung the old implementation.
        assert len({len(x) for x in rows})>1
        result=aggregate(rows[rank])
        expected={k:statistics.mean([r[k] for r in rows if r.get(k) is not None]) if any(r.get(k) is not None for r in rows) else None for k in set().union(*rows)}
        assert set(result)==set(expected)
        for k in expected:
            if expected[k] is None:assert result[k] is None
            else:assert abs(result[k]-expected[k])<=1e-10*max(1,abs(expected[k])),(k,result[k],expected[k])
        assert result['frozen/original_gradients_absent']==1.
        # Exercise reversed input order and a changing schema on the next step.
        synthetic=dict(shared=float(rank),some=None,**({'only_rank0':7.} if rank==0 else {}))
        repeated=aggregate(synthetic)
        assert repeated==dict(shared=3.5,some=None,only_rank0=7.)
        report=dict(passed=True,backend=backend,world=8,actual_failed_rank_field_counts=[len(x) for x in rows],ordered_union_field_count=len(expected),actual_per_rank_data_mean_matches_reference=True,missing_diagnostic_not_zero_imputed=True,frozen_gradient_absence_aggregate_exactly_one=True,next_step_schema_change_passed=True)
        if rank==0:
            (R/'validation'/('METRIC_SYNC_'+backend.upper()+'.json')).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
        dist.barrier()
    finally:dist.destroy_process_group()

if __name__=='__main__':
    if 'RANK' in os.environ:worker()
    else:
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=8',str(Path(__file__).resolve())],cwd=R,check=True)
