"""Formal A-Global metrics and room-paired CIs; no local causal claims."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from sprecon.siu3r_protocol import frame_rows,KEYS

def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def csvwrite(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);run=p.parse_args().run
    cfg=read(run/'B1/configuration.json');doc=Path(cfg['report_directory']);label=cfg['stage_a_label']
    result=read(run/'B1/siu3r/RESULTS.json');assert result['training_epochs']==4 and result['windows']==1860
    assert read(run/'B1/siu3r/FORMAL_COMPLETE.json')['status']=='PASSED'
    baseline=read(Path(cfg['reference_B1_run'])/'siu3r/RESULTS.json')
    frames=frame_rows(run,'B1');csvwrite(doc/'PER_VIEW_RESULTS.csv',frames)
    with (Path(cfg['reference_report'])/'PER_VIEW_RESULTS.csv').open() as f:old=[r for r in csv.DictReader(f) if r['arm']=='B1']
    identity=lambda r:(r['room'],r['split'],r['name'],str(r['frame']))
    # Inspect actual exported field schema before any pairing, fail closed on missing keys.
    keys=[k for k in ['room','split','window','name','frame','frame_id'] if k in frames[0] and k in old[0]]
    assert 'room' in keys and 'split' in keys and len(keys)>=4,keys
    key=lambda r:tuple(str(r[k]) for k in keys)
    lookup={key(r):r for r in old};assert len(lookup)==len(old)
    assert set(lookup)=={key(r) for r in frames}
    rooms=[]
    for room in sorted({r['room'] for r in frames}):
        current=[r for r in frames if r['room']==room and r['split']=='novel']
        paired=[lookup[key(r)] for r in current]
        row=dict(room=room,views=len(current))
        for metric in KEYS:row['delta_'+metric]=float(np.mean([float(r[metric])-float(b[metric]) for r,b in zip(current,paired)]))
        rooms.append(row)
    csvwrite(doc/'PAIRED_PER_ROOM.csv',rooms);rng=np.random.default_rng(20261123);summary={}
    for metric in KEYS:
        d=np.array([r['delta_'+metric] for r in rooms]);boot=rng.choice(d,(10000,len(d)),replace=True).mean(1)
        summary[metric]=dict(mean=float(d.mean()),median=float(np.median(d)),better_room_fraction=float(np.mean(d>0 if metric in ('psnr','ssim') else d<0)),ci95=np.quantile(boot,[.025,.975]).tolist())
    write(doc/'PAIRED_CONFIDENCE_INTERVALS.json',dict(rooms=len(rooms),seed=20261123,repeats=10000,metrics=summary,scope='room uncertainty conditional on one training seed'))
    updates=[]
    for rank in range(8):
        rows=[json.loads(s) for s in (run/f'B1/train/updates_rank{rank:02d}.jsonl').read_text().splitlines()];assert len(rows)==4172
        updates+=rows
    costs=dict(max_peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in updates),rank_mean_step_seconds=float(np.mean([r['seconds'] for r in updates])),rank0_sum_step_seconds=sum(r['seconds'] for r in updates[:4172]),trainable_parameters=read(run/'B1/train/INITIALIZATION_IDENTITY.json')['common_trainable_parameter_count'])
    write(doc/'COSTS.json',costs)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.plot([1024,cfg['token_count']],[baseline['novel']['psnr'],result['novel']['psnr']],'o-');ax.set(xlabel='Tokens (65536 total GS)',ylabel='Official Novel4 PSNR (dB)',title='A0 vs '+label+'; seed42');fig.savefig(doc/'TOKEN_PSNR.png');plt.close(fig)
    text=['# A-Global 正式固定预算结果',f'{label}: {cfg["token_count"]}×{cfg["children_per_token"]}=65536 GS；4 Epoch/4172更新；seed42。', '|配置|PSNR|SSIM|LPIPS|对齐AbsRel|对齐RMSE|','|---|---:|---:|---:|---:|---:|']
    for name,r in [('A0 B1',baseline),(label,result)]:text.append('|'+name+'|'+'|'.join(f'{r["novel"][k]:.6f}' for k in KEYS)+'|')
    text += [f'当前 checkpoint SHA256: `{result["checkpoint_sha256"]}`。配置与命令见本组 configuration.json、*.sbatch 和 SOURCE_SHA256SUMS。', '房间配对CI见 PAIRED_CONFIDENCE_INTERVALS.json；训练开销见 COSTS.json。Depth沿用SIU3R scale-shift对齐，不能解释为原始米制几何误差。', '全局变化不能替代局部机制证据。逐GS贡献、统一像素区域分解、Token空间组织及局部反事实仍需独立完成；不由这些全局指标判断H1/H2成立。']
    (doc/'STAGE_A_GLOBAL_RESULTS.md').write_text('\n\n'.join(text)+'\n')
    write(run/'COMPLETE.json',dict(status='FORMAL_METRICS_AND_ROOM_COMPARISON_COMPLETE',remaining=['spatial/contribution/paired-region diagnostics','A-Local'],checkpoint_sha256=result['checkpoint_sha256']))
if __name__=='__main__':main()
