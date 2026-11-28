"""Audit the sequential pilot; trends are recorded, never selected for desired PSNR."""
import argparse,json,math
from pathlib import Path
import numpy as np

def gate(arm):
    cfg=json.loads((arm/'configuration.json').read_text());rows=[]
    for rank in range(8):
        root=arm/'pilot/smoke'
        r=[json.loads(s) for s in (root/f'updates_rank{rank:02d}.jsonl').read_text().splitlines()]
        assert len(r)==32 and [v['update'] for v in r]==list(range(1,33))
        assert all(math.isfinite(v[k]) for v in r for k in ['loss_recon','gradient_norm','seconds','peak_allocated_bytes'])
        assert json.loads((root/f'UPDATE_AUDIT_rank{rank:02d}.json').read_text())['status']=='PASSED'
        rows+=r
    receipt=json.loads((root/'SMOKE_PASSED.json').read_text());assert receipt['status']=='PASSED'
    result=dict(status='PASSED',updates=32,ranks=8,mode='short_training_engineering_gate_not_formal_quality',seed=42,
        loss_first8=float(np.mean([r['loss_recon'] for r in rows if r['update']<=8])),loss_last8=float(np.mean([r['loss_recon'] for r in rows if r['update']>24])),
        peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),mean_step_seconds=float(np.mean([r['seconds'] for r in rows])),
        trend_caveat='Different windows and warmup; no monotonic-loss gate or comparison with A0',pilot_weights_reused=False,tokens=cfg['token_count'],children=cfg['children_per_token'])
    (arm/'PILOT_GATE.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',type=Path,required=True);gate(p.parse_args().arm)
