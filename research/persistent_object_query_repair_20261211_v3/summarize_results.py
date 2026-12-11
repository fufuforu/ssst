"""Collect only actual receipts/results; absent experiments remain NOT_RUN."""
import csv,json
from pathlib import Path

def main():
    root=Path(__file__).resolve().parent;rows=[];status={}
    for variant in ('P0','P1a','P1b','P2a','P2b'):
        gate=root/'gates'/(variant+'_GPU_GATE.json')
        complete=root/'run'/variant/'COMPLETE.json'
        status[variant]=dict(gate=json.loads(gate.read_text())['status'] if gate.exists() else ('NOT_APPLICABLE' if variant=='P0' else 'NOT_RUN'),training=json.loads(complete.read_text())['status'] if complete.exists() else ('FROZEN_BASELINE' if variant=='P0' else 'NOT_RUN'))
        for p in sorted((root/'evaluation').glob(variant+'_step*.json')):
            report=json.loads(p.read_text())
            if report.get('status')!='COMPLETED' or 'by_rendering_mode' not in report:continue
            for mode,scopes in report['by_rendering_mode'].items():
                for scope,metrics in scopes.items():rows.append(dict(variant=variant,step=report['step'],label=report['label'],mode=mode,scope=scope,windows=report['windows'],**{k:metrics.get(k) for k in ('mIoU','T_mIoU','T_SR','psnr','ssim','lpips')}))
    result=dict(status=status,metrics=rows,interpretation='Only completed measured values included. Missing gate/training/holdout is not success or a negative result. Paired P2 inference off/shuffle controls are not shuffled-history retraining.')
    folder=root/'reports';folder.mkdir(exist_ok=True)
    (folder/'RESULTS_STATUS.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    if rows:
        with (folder/'METRIC_CURVES.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(status))

if __name__=='__main__':main()
