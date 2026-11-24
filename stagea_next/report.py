"""Official reconstruction/understanding results against the exact A2 epoch4 source."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
from sprecon.siu3r_protocol import frame_rows,KEYS

def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
    with Path(p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def understanding_metrics(values):
    result={}
    for key in ['context_miou','target_miou','context_pq','target_pq','context_map','target_map']:
        value=values[key]
        if key.endswith('_map') and isinstance(value,dict):value=value['map']
        value=float(value)
        if not math.isfinite(value):raise ValueError('Nonfinite understanding metric: '+key)
        result[key]=value
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path);args=p.parse_args();run=args.run
    cfg=read(run/'B1/configuration.json');doc=args.out or Path(cfg['report_directory']);doc.mkdir(parents=True,exist_ok=True);r=read(run/'B1/siu3r/RESULTS.json')
    assert read(run/'B1/siu3r/FORMAL_COMPLETE.json')['status']=='PASSED' and r['training_epochs']==cfg['cumulative_epochs']
    baseline=read(Path(cfg['reference_B1_run'])/'siu3r/RESULTS.json');rows=frame_rows(run,'B1');csvwrite(doc/'PER_VIEW_RESULTS.csv',rows)
    with (Path(cfg['reference_report'])/'PER_VIEW_RESULTS.csv').open() as f:old=list(csv.DictReader(f))
    key=lambda v:(v['room'],v['window'],v['split'],str(v['frame']));lookup={key(v):v for v in old};assert len(lookup)==len(old)==len(rows) and set(lookup)=={key(v) for v in rows}
    rooms=[]
    for room in sorted({v['room'] for v in rows}):
        rr=[v for v in rows if v['room']==room and v['split']=='novel']
        rooms.append(dict(room=room,views=len(rr),**{'delta_'+k:float(np.mean([float(v[k])-float(lookup[key(v)][k]) for v in rr])) for k in KEYS}))
    csvwrite(doc/'PAIRED_PER_ROOM.csv',rooms);rng=np.random.default_rng(20261124);ci={}
    for k in KEYS:
        d=np.array([v['delta_'+k] for v in rooms]);b=rng.choice(d,(10000,len(d))).mean(1);ci[k]=dict(mean=float(d.mean()),median=float(np.median(d)),ci95=np.quantile(b,[.025,.975]).tolist())
    write(doc/'PAIRED_CONFIDENCE_INTERVALS.json',dict(rooms=len(rooms),metrics=ci,scope='Physical rooms conditional on one seed; versus original A2 fresh4'))
    understanding=understanding_metrics(r['novel'])
    assert all(math.isfinite(float(v)) for v in understanding.values());write(doc/'UNDERSTANDING_RESULTS.json',understanding)
    fullbaseline=Path(cfg['full_baseline_run'])/'B1/siu3r/RESULTS.json'
    ub=understanding_metrics(read(fullbaseline)['novel']) if fullbaseline.exists() else None
    if ub:write(doc/'UNDERSTANDING_COMPARISON.json',dict(current=understanding,baseline={k:ub[k] for k in understanding},difference={k:float(v)-float(ub[k]) for k,v in understanding.items()},note='Official dataset-level scores; no invented per-room CI'))
    costs=[]
    for rank in range(0 if cfg.get('eval_only') else cfg.get('world_size',8)):
        rr=[json.loads(line) for line in (run/f'B1/train/updates_rank{rank:02d}.jsonl').read_text().splitlines()];assert len(rr)==4172;costs+=rr
    write(doc/'COSTS.json',dict(new_training_updates=0,baseline_retrained=False)) if cfg.get('eval_only') else write(doc/'COSTS.json',dict(max_peak_allocated_bytes=max(v['peak_allocated_bytes'] for v in costs),mean_step_seconds=float(np.mean([v['seconds'] for v in costs])),trainable_parameters=read(run/'B1/train/INITIALIZATION_IDENTITY.json')['common_trainable_parameter_count']))
    text=['# A2 后续正式评测',cfg['experiment_id'],f"重建4096×16=65536GS；理解宽度{cfg['understanding_width']}，读取{cfg['understanding_variant']}；累计{cfg['cumulative_epochs']}epoch，新增训练{0 if cfg.get('eval_only') else 4}epoch。",'|配置|Novel PSNR|SSIM|LPIPS|对齐AbsRel|对齐RMSE|','|---|---:|---:|---:|---:|---:|']
    for name,res in [('A2原fresh4',baseline),(cfg['experiment_id'],r)]:text.append('|'+name+'|'+'|'.join(f'{res["novel"][k]:.6f}' for k in KEYS)+'|')
    text+=['理解：'+json.dumps(understanding,ensure_ascii=False),'上述context_*对应Context2；target_*来自单独导出的Novel4，不含Context。官方分割与图像/深度评测启用。','重建房间CI见PAIRED_CONFIDENCE_INTERVALS.json。新宽度与anchor读取同时变化，单种子，不能当作单一维度因果消融。','保留VGGT/SAM冻结、Context-only理解监督与梯度隔离，L_U不反传重建。主模型epoch数不包含冻结几何预适配。']
    (doc/'RESULTS.md').write_text('\n'.join(text)+'\n');write((doc if args.out else run)/'COMPLETE.json',dict(status='FORMAL_RECONSTRUCTION_AND_UNDERSTANDING_COMPLETE',checkpoint_sha256=r['checkpoint_sha256'],cumulative_epochs=cfg['cumulative_epochs']))
if __name__=='__main__':main()
