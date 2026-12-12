import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    rows=[]
    for arm in ('A','B','C'):
        done=json.loads((ROOT/'runs'/arm/'COMPLETE.json').read_text());assert done['status']=='COMPLETED' and done['epochs']==1 and done['updates']==1043
        for step in (0,100,300,500,1043):
            for split in ('stageA','holdout'):
                p=ROOT/'evaluation'/f'{arm}_step{step:03d}_{split}.json'
                if not p.exists():continue
                d=json.loads(p.read_text());assert d['status']=='COMPLETED'
                for mode,scopes in d['by_rendering_mode'].items():
                    m=scopes['all_target6'];rows.append(dict(arm=arm,step=step,split=split,mode=mode,windows=d['windows'],**{k:m[k] for k in ('mIoU','T_mIoU','T_SR','psnr','ssim','lpips')}))
    report=dict(status='COMPLETED',epochs=1,updates=1043,global_batch=8,shared_initialization=True,metrics=rows,
        interpretation='A vs B is the full persistent pipeline comparison. B vs C isolates the extra gated residual updater and its additional2506753 parameters. One epoch is an initial screening, not a convergence/generalization claim.')
    (ROOT/'reports/RESULTS.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (ROOT/'reports/METRICS.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('All three one-epoch trials completed')
if __name__=='__main__':main()
