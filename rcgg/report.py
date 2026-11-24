"""Paired formal metrics, honest mechanism report and shared-range diagnostics."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch

KEYS=['psnr','ssim','lpips','absrel','rmse']
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvread(p):
    with Path(p).open() as f:return list(csv.DictReader(f))

def figures(run):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    base=Path(read(run/'B1/configuration.json')['reference_B1_run'])/'siu3r/evaluation/all'
    selected=run/'B1/siu3r/evaluation/rcgg_diagnostics';paths=sorted(selected.glob('*/SUMMARY.json'));summaries=[]
    for p in paths:
        info=read(p);summaries.append(info);folder=p.parent;data=torch.load(folder/'RENDERS.pt',map_location='cpu',weights_only=False)
        name=info['name'];record=next(r for r in read(run/'B1/siu3r/evaluation/export_complete.json')['records'] if r['name']==name)
        frame=record['frame_ids'][2];scene=name.split('_context')[0];stem=scene+'_'+str(frame)+'.png'
        b0=np.asarray(Image.open(base/name/'rgb'/stem).convert('RGB'))/255.
        # Original save_depth stores meters*1000 in uint16.
        b0d=np.asarray(Image.open(base/name/'depth'/stem),dtype=float)/1000.
        gt=data['gt_rgb'][0,2].numpy().transpose(1,2,0);b1=data['rgb'][0,2].numpy().transpose(1,2,0);gd=data['gt_depth'][0,2,0].numpy();b1d=data['depth'][0,2,0].numpy()
        rgbmax=max(np.abs(b0-gt).mean(-1).max(),np.abs(b1-gt).mean(-1).max(),1e-6)
        valid=gd>0;dmax=max(float(np.quantile(gd[valid],.99)),1) if valid.any() else 1
        derrmax=max(np.abs(b0d-gd)[valid].max(),np.abs(b1d-gd)[valid].max(),1e-6) if valid.any() else 1
        fig,axes=plt.subplots(3,4,figsize=(15,10))
        images=[(gt,'GT RGB',None,None),(b0,'B0 RGB',None,None),(b1,'B1 RGB',None,None),(np.abs(b1-gt).mean(-1),'B1 RGB error',rgbmax,'magma'),(gd,'GT depth',dmax,'viridis'),(b0d,'B0 depth',dmax,'viridis'),(b1d,'B1 depth',dmax,'viridis'),(np.where(valid,np.abs(b1d-gd),0),'B1 depth error',derrmax,'magma'),(np.abs(b0-gt).mean(-1),'B0 RGB error',rgbmax,'magma'),(np.where(valid,np.abs(b0d-gd),0),'B0 depth error',derrmax,'magma')]
        for ax,(im,title,vmax,cmap) in zip(axes.flat,images):ax.imshow(im,cmap=cmap,vmin=0 if vmax else None,vmax=vmax);ax.set_title(title);ax.axis('off')
        for ax in list(axes.flat)[len(images):]:ax.axis('off')
        from stagea_gain.metrics import region_features
        _,edge=region_features(gt,gd)
        info['raw_selected_view_depth']={}
        for label,dep in [('B0',b0d),('B1',b1d)]:
            err=dep-gd;mask=edge&valid
            info['raw_selected_view_depth'][label]=dict(absrel=float(np.mean(abs(err[valid])/gd[valid])) if valid.any() else None,rmse=float(np.sqrt(np.mean(err[valid]**2))) if valid.any() else None,boundary_mae=float(np.mean(abs(err[mask]))) if mask.any() else None)
        fig.suptitle(name+' Novel view; shared ranges; raw depth (official table uses alignment)');fig.tight_layout();fig.savefig(folder/'COMPARISON.png');plt.close(fig)
        maps=np.load(folder/'RESPONSIBILITY_MAPS.npz');fig,axes=plt.subplots(1,5,figsize=(20,4))
        for ax,key in zip(axes,maps.files):
            im=maps[key][0,2,0];bound=max(np.quantile(abs(im),.99),1e-8);signed=key in ['scale','opacity'];ax.imshow(im,cmap='coolwarm' if signed else 'viridis',vmin=-bound if signed else 0,vmax=bound);ax.set_title(key);ax.axis('off')
        fig.tight_layout();fig.savefig(folder/'RESPONSIBILITY.png');plt.close(fig)
    assert len(paths)==16,'Missing preselected diagnostic scenes'
    return summaries

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);run=p.parse_args().run;doc=run/'reports'
    old=read(doc/'B0_RESULTS.json');full=read(run/'B1/siu3r/RESULTS.json');disabled=read(run/'B1_disabled/siu3r/RESULTS.json')
    assert all(r['training_epochs']==4 and r['windows']==1860 for r in [old,full,disabled])
    text=['# RCGG 4096×16 四轮实验报告','B0复用Stage A A2，B1从同一seed42/ZERO及冻结预适配VGGT条件开始，4172次更新。未使用训练后B0权重初始化。新增模块无GT前馈输入、无新增损失。']
    for split,label in [('context','Context2'),('novel','Strict Novel4')]:
        text += [f'## {label}','|模型|Token|GS|PSNR↑|SSIM↑|LPIPS↓|AbsRel↓|RMSE↓|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,r in [('B0',old),('B1 Full',full),('B1 Residual-disabled',disabled)]:text.append('|'+name+'|4096|65536|'+'|'.join(f'{r[split][k]:.6f}' for k in KEYS)+'|')
        text.append('|Delta B1−B0|—|—|'+'|'.join(f'{full[split][k]-old[split][k]:+.6f}' for k in KEYS)+'|')
    # Same individual view IDs, report room uncertainty conditional on seed42.
    from sprecon.siu3r_protocol import frame_rows
    frames=frame_rows(run,'B1');baseline=csvread(Path(read(run/'B1/configuration.json')['reference_report'])/'PER_VIEW_RESULTS.csv')
    keys=[k for k in ['room','split','window','name','frame','frame_id'] if k in frames[0] and k in baseline[0]]
    assert 'room' in keys and 'split' in keys and len(keys)>=4
    key=lambda r:tuple(str(r[k]) for k in keys)
    lookup={key(r):r for r in baseline};assert len(lookup)==len(baseline) and set(lookup)=={key(r) for r in frames}
    ci={};rng=np.random.default_rng(20261124)
    for k in KEYS:
        diffs=[]
        for room in sorted({r['room'] for r in frames}):
            rows=[r for r in frames if r['room']==room and r['split']=='novel']
            diffs.append(np.mean([float(r[k])-float(lookup[key(r)][k]) for r in rows]))
        d=np.array(diffs);ci[k]=dict(mean=float(d.mean()),ci95=np.quantile(rng.choice(d,(10000,len(d)),replace=True).mean(1),[.025,.975]).tolist())
    write(doc/'PAIRED_ROOM_CI.json',ci)
    summary=figures(run);write(doc/'DIAGNOSTICS.json',summary)
    # Reuse already verified B0 diagnostics; do not rerun or select a new B0.
    olddiag=run.parent/'stage_a_repairs_20261124_v1/gain/gpu/A2_GEOMETRY_AND_UTILIZATION.csv'
    prior={r['window']:r for r in csvread(olddiag)}
    paired=[]
    for s in summary:
        assert s['name'] in prior
        ref=prior[s['name']];values={}
        for key in ['gs_to_surface_m_mean','anchor_coverage_05cm','gs_nearest_neighbor_m_mean','novel_gs_ess_fraction','novel_gs_effective_absolute_fraction','novel_contribution_weighted_surface_distance_m']:
            values[key]=dict(B0=float(ref[key]),B1=float(s['geometry'][key]),delta=float(s['geometry'][key])-float(ref[key]))
        paired.append(dict(window=s['name'],metrics=values))
    write(doc/'PAIRED_GEOMETRY_AND_CONTRIBUTION.json',paired)
    infer={}
    for arm in ['B1','B1_disabled']:
        recs=read(run/arm/'siu3r/evaluation/export_complete.json')['records']
        infer[arm]=dict(mean_seconds=float(np.mean([r['generation_seconds'] for r in recs])),max_peak_bytes=max(r['inference_peak_bytes'] for r in recs))
    write(doc/'INFERENCE_COSTS.json',infer)

    logs=[json.loads(s) for s in (run/'B1/train/updates_rank00.jsonl').read_text().splitlines()];assert len(logs)==4172
    costs=dict(added_parameters=read(doc/'CPU_PREFLIGHT.json')['added_parameters'],training_peak_bytes=max(r['peak_allocated_bytes'] for r in logs),mean_step_seconds=float(np.mean([r['seconds'] for r in logs])),baseline_mean_step_seconds=read(run/'BASELINE_PROVENANCE.json')['training']['elapsed_seconds']/4172)
    write(doc/'COSTS.json',costs)
    gain=full['novel']['psnr']-old['novel']['psnr'];depthgain=full['novel']['absrel']-old['novel']['absrel']
    support=float(np.mean([s['responsibility']['supported_fraction'] for s in summary]));position=float(np.mean([s['responsibility']['position_residual']['mean'] for s in summary]));competition=float(np.mean([s['responsibility']['competition']['mean'] for s in summary]))
    text += ['## 机制与限制',f'Novel4 PSNR变化 {gain:+.6f} dB；AbsRel变化 {depthgain:+.6f}。完整房间配对CI见PAIRED_ROOM_CI.json。不能只凭PSNR判定全面优于。',f'16个预先选定窗口的有效支持比例均值 {support:.4%}，无支持比例 {1-support:.4%}；位置修正均值 {position:.6g}（内部坐标）；竞争度均值 {competition:.6f}。具体Mass/ESS/分组属性变化及Pointmap→GT误差见DIAGNOSTICS.json，逐GS数据与图见rcgg_diagnostics。', '这些统计说明距离竞争是否分配不同支持，以及残差是否参与输出；不能独立证明渲染冲突的因果机制。高熵表示当前距离模型下的歧义。Pointmap到GT距离与属性修正的对应关系为离线相关证据，不能隔离Pointmap误差的因果影响。', 'Residual-disabled使用相同训练后B1参数，关闭新增残差；有训练—推理分布偏移，不能称为独立训练消融。', 'Depth主表沿用官方SIU3R scale-shift对齐；图中为原始米制深度。GT仅用于原监督与离线诊断。GS到GT表面只针对深度可观测表面，不是完整Mesh。',f'推理开销（Full/Residual-disabled）：{json.dumps(infer,ensure_ascii=False)}。训练开销：{json.dumps(costs,ensure_ascii=False)}。CPU KD-tree精确查询包含设备往返；KNN与聚合分别计时，统计见训练RCGG_DIAGNOSTICS日志。', '当前实验只含一个训练种子。若指标不佳，结合有效支持率、Pointmap误差、属性调整及Full/disabled差异定位关联、描述、属性映射或优化；本实验不自动添加模块/损失或修改基线。支持区域与有效渲染贡献应共同评估，不能由几何中心距离直接推出NVS改善。']
    (doc/'REPORT_ZH.md').write_text('\n\n'.join(text)+'\n')
    write(run/'COMPLETE.json',dict(status='METRICS_AND_PRESELECTED_DIAGNOSTICS_COMPLETE',windows=1860,diagnostic_windows=16,training_models=1,report=str(doc/'REPORT_ZH.md')))
if __name__=='__main__':main()
