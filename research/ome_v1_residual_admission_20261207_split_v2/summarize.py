"""Aggregate every arm, record failures and budget mismatch; no best-case filter."""
from pathlib import Path
from collections import defaultdict
import json,math,sys
import numpy as np
R=Path(__file__).resolve().parent


def aggregate(metrics):
    rgb={k:[x for row in metrics for x in row['rgb'][k]] for k in ['psnr','ssim']}
    semantic=[f['mIoU18'] for row in metrics for f in row['semantic_frames'] if f['mIoU18'] is not None]
    objects=sum(row['num_GT_objects'] for row in metrics)
    return dict(psnr=float(np.mean(rgb['psnr'])),ssim=float(np.mean(rgb['ssim'])),mIoU=float(np.mean(semantic)) if semantic else None,T_mIoU=sum(row['T_mIoU_sum'] for row in metrics)/objects if objects else None,T_SR=sum(row['T_SR_sum'] for row in metrics)/objects if objects else None,frames=len(rgb['psnr']),objects=objects)


def main():
    rows=[];failures=[];traces=[];cases={};grouped=defaultdict(list)
    for kind in ['long','short']:
        files=sorted((R/'run'/kind).glob('*.json'))
        expected=12*13 if kind=='long' else 1860*5
        if len(files)!=expected:raise RuntimeError(f'{kind}: {len(files)} files, expected {expected}; refuse partial success')
        for p in files:
            x=json.loads(p.read_text());case=int(p.name.split('_')[0]);cases[kind,case,x['mode'],x['threshold']]=x
            if x['status']!='COMPLETED':failures.append(dict(file=str(p.relative_to(R)),status=x['status'],error=x.get('error')))
            for prefix,scopes in x.get('prefixes',{}).items():
                n=int(prefix)
                for scope,value in scopes.items():grouped[kind,x['mode'],x['threshold'],n,scope].append((x,value))
    for key,items in sorted(grouped.items()):
        kind,mode,t,n,scope=key;metric=aggregate([m for _,m in items]);frames=[x for report,_ in items for x in report['frames'][:n]]
        last=[report['frames'][n-1] for report,_ in items]
        reference=[];mismatch=[]
        for report,_ in items:
            if mode in ['random','geometry','error_before']:
                case=report['sequence'].get('source_index')
                if case is None:case=next(i for i,s in enumerate(json.loads((R/'STREAMS.json').read_text())['streams']) if s['scene']==report['sequence']['scene'])
                ref=cases[kind,case,'error_after',t]
                if len(ref.get('frames',[]))>=n:
                    a=report['frames'][n-1]['cumulative_tokens'];b=ref['frames'][n-1]['cumulative_tokens'];mismatch.append(abs(a-b)/max(b,1))
        row=dict(kind=kind,mode=mode,threshold=t,prefix=n,scope=scope,cases=len(items),metrics=metric,mean_new_tokens=float(np.mean([v['new_tokens'] for v in frames])),mean_cumulative_tokens=float(np.mean([v['cumulative_tokens'] for v in last])),mean_Gaussians=float(np.mean([v['gaussians'] for v in last])),mean_scene_bytes=float(np.mean([v['scene_storage_bytes'] for v in last])),mean_KV_bytes=float(np.mean([v['backbone_KV_bytes'] for v in last])),mean_step_ms=1000*float(np.mean([v['step_seconds'] for v in frames])),p95_step_ms=1000*float(np.quantile([v['step_seconds'] for v in frames],.95)),max_allocated_GiB=max(v['peak_allocated_bytes'] for v in frames)/2**30,max_reserved_GiB=max(v['peak_reserved_bytes'] for v in frames)/2**30,budget_overflow_tokens=sum(v['ome'].get('budget_overflow',0) for v in frames),max_budget_mismatch_fraction=max(mismatch) if mismatch else None,budget_matched_within_5pct=all(v<=.05 for v in mismatch) if mismatch else None)
        rows.append(row)
        if scope=='novel':
            for report,_ in items:
                for v in report['frames'][:n]:
                    traces.append(dict(kind=kind,mode=mode,threshold=t,prefix=n,frame=v['frame'],new_tokens=v['new_tokens'],cumulative_tokens=v['cumulative_tokens']))
    absorption=[]
    for key,x in cases.items():
        if x['mode']!='error_after':continue
        for frame in x.get('frames',[]):
            s=frame['ome']
            if 'history_before_rgb_l1' in s:
                before=s['history_before_rgb_l1'];after=s['history_after_rgb_l1']
                absorption.append(dict(kind=key[0],threshold=x['threshold'],before=before,after=after,delta=after-before,reduced=after<before))
    absorption_summary=[]
    for kind in ['long','short']:
        for t in [.25,.75,1.5]:
            a=[v for v in absorption if v['kind']==kind and v['threshold']==t]
            if a:absorption_summary.append(dict(kind=kind,threshold=t,transitions=len(a),mean_before=float(np.mean([v['before'] for v in a])),mean_after=float(np.mean([v['after'] for v in a])),mean_after_minus_before=float(np.mean([v['delta'] for v in a])),fraction_improved=float(np.mean([v['reduced'] for v in a]))))
    comparisons=[]
    for kind,n,thresholds in [('long',32,[.25,.75,1.5]),('short',2,[.75])]:
        for t in thresholds:
            for mode in ['random','geometry','error_before']:
                deltas=[];total=0
                for (k,case,m,tt),a in cases.items():
                    if (k,m,tt)!=(kind,'error_after',t) or str(n) not in a.get('prefixes',{}):continue
                    b=cases.get((kind,case,mode,t),{})
                    if str(n) not in b.get('prefixes',{}):continue
                    total+=1
                    budget=a['frames'][n-1]['cumulative_tokens'];other=b['frames'][n-1]['cumulative_tokens']
                    if abs(budget-other)/max(budget,1)>.05:continue
                    am=aggregate([a['prefixes'][str(n)]['novel']]);bm=aggregate([b['prefixes'][str(n)]['novel']])
                    deltas.append({key:am[key]-bm[key] for key in ['psnr','ssim','mIoU','T_mIoU'] if am[key] is not None and bm[key] is not None})
                if deltas:comparisons.append(dict(kind=kind,prefix=n,threshold=t,control=mode,completed_pairs=total,budget_matched_pairs=len(deltas),mean_Novel_delta={key:float(np.mean([v[key] for v in deltas if key in v])) for key in deltas[0]},PSNR_win_fraction=float(np.mean([v['psnr']>0 for v in deltas]))))
    baseline=json.loads((R/'reference/BASELINE_89567.json').read_text())['by_rendering_mode']['online']['all_target6']
    replay=next((x for x in rows if x['kind']=='short' and x['mode']=='all' and x['scope']=='online_all'),None)
    tolerances=dict(psnr=.02,ssim=.001,mIoU=.002,T_mIoU=.002,T_SR=.005)
    baseline_check=dict(passed=bool(replay and replay['cases']==1860),tolerances=tolerances,delta={})
    if replay:
        baseline_check['delta']={key:replay['metrics'][key]-baseline[key] for key in tolerances}
        baseline_check['passed'] &= all(abs(baseline_check['delta'][key])<=tol for key,tol in tolerances.items())
    status='BASELINE_MISMATCH' if not baseline_check['passed'] else ('COMPLETED_WITH_CAPACITY_FAILURES' if failures else 'COMPLETED')
    summary=dict(status=status,training_updates=0,checkpoint_training_job=89557,rows=rows,failures=failures,absorption=absorption_summary,paired_comparisons=comparisons,baseline_89567_replay=baseline_check,all_admission_is_full_budget_reference=True,controls_use_dynamic_error_after_budget_replay=True,GT_used_for_admission=False,hardware_by_suite=dict(long='4x RTX A6000 on 3dimage-16, including migrated completed cases from 89571 (A6000 on 3dimage-15)',short='8x RTX 4090 on 3dimage-17'),cross_suite_timing_comparison_valid=False)
    (R/'run/SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    lines=['# OME V1 动态 Admission：冻结权重实验结果','',f"状态：{summary['status']}。新训练更新0；权重来自89557。所有预设阈值均报告，不按测试质量挑选。",'', 'All Admission 是完整预算参考；其余三个对照重放 Error-After 的动态新增数量，保护项超预算时不强行删减。预算偏差大于5%的组不视为严格匹配。', '', '|测试|方式|阈值|Context|范围|窗口数|PSNR|SSIM|mIoU%|T-mIoU%|T-SR%|累计Token|GS|ms/帧|峰值GiB|预算偏差|','|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in rows:
        if x['scope'] not in ['novel','online_all']:continue
        m=x['metrics'];pct=lambda k:'NA' if m[k] is None else f"{100*m[k]:.3f}"
        budget='—' if x['max_budget_mismatch_fraction'] is None else f"{100*x['max_budget_mismatch_fraction']:.2f}%"
        lines.append(f"|{x['kind']}|{x['mode']}|{x['threshold']:g}|{x['prefix']}|{x['scope']}|{x['cases']}|{m['psnr']:.4f}|{m['ssim']:.4f}|{pct('mIoU')}|{pct('T_mIoU')}|{pct('T_SR')}|{x['mean_cumulative_tokens']:.1f}|{x['mean_Gaussians']:.1f}|{x['mean_step_ms']:.1f}|{x['max_allocated_GiB']:.2f}|{budget}|")
    lines+=['','## 历史更新的吸收效果','','以下是同一当前观测下，仅历史GS在更新前/后的RGB L1配对比较；不是混入当前Token后的误差。']
    for a in absorption_summary:lines.append(f"- {a['kind']}，阈值{a['threshold']:g}：{a['transitions']}次；before={a['mean_before']:.6f}，after={a['mean_after']:.6f}，均值变化={a['mean_after_minus_before']:+.6f}；改善比例={a['fraction_improved']:.1%}。")
    lines+=['','## 相近预算下的配对对照','','只纳入双方已完成且累计Token偏差<=5%的预设样本对，数量明确列出；没有按质量筛选。正数代表Error-After更高。']
    for a in comparisons:
        lines.append(f"- {a['kind']}，阈值{a['threshold']:g} vs {a['control']}：完成{a['completed_pairs']}对，预算匹配{a['budget_matched_pairs']}对；Novel平均Δ={a['mean_Novel_delta']}，PSNR胜出比例={a['PSNR_win_fraction']:.1%}。")
    lines+=['','## 硬件拆分说明','','长序列全部使用A6000，短窗口全部使用17节点4090；每套内部五类算法使用相同硬件。长序列已测28.459GiB峰值，不能放入24GB 4090。89571已完成的长序列逐例hash迁移后复用，其余继续A6000。两套数据的时间和显存不能直接横向比较。']
    lines+=['','## 既有基线重放校验','',f"89567 All6 Online重放是否通过预设跨设备容差：{baseline_check['passed']}；差值={baseline_check['delta']}。未通过时不对Admission可行性作成功结论。"]
    lines+=['','## 解释边界','','- 长序列为12个独立验证场景，每条最多32Context+4Novel，检查2/8/16/32帧前缀；短序列使用原1860窗口2Context+4Novel。两组不可混合平均。','- 主重建指标使用预测相机；Admission只读当前RGB和因果学生/教师预测，不读GT几何。GT语义仅用于评分。','- 阈值评分是启发式剩余需求，不保证选中Token一定降低真实渲染误差。误差和几何对照均使用更新后的候选Token，只有历史误差来源不同。','- 报告逐帧端到端step时间，包含Admission及诊断用before/after历史回渲；不包含GT评分和Novel评测。诊断开销另由每帧history_renders记录。','- 场景Token存储、总CUDA峰值和backbone KV分别报告。Admission不减少原始backbone KV，不应将场景压缩等同于整体GPU显存同比下降。','- 新ID、Stuff新路由、未知/低置信度/无可靠可见足迹受到保护，可能形成压缩下限。原ID词表耗尽或OOM作为容量失败报告，不静默替换样本。','- T-SR是原协议的可见帧非空指标，不能当作正确跟踪率；mIoU/T-mIoU按原v4规则计算。']
    if failures:lines+=['',f'共有{len(failures)}个容量/参考失败；详情见SUMMARY.json，结论必须注明各前缀实际完成数。']
    lines+=['','## 32帧可行性判据（预先声明）','','探索性判据：相对All Admission，Token减少至少20%，Novel PSNR下降不超过0.3dB、SSIM不超过0.01、mIoU/T-mIoU不超过1个百分点。不是统计等效性证明；12场景规模有限。']
    ref=next((x for x in rows if x['kind']=='long' and x['mode']=='all' and x['prefix']==32 and x['scope']=='novel'),None)
    if ref:
        for x in rows:
            if x['kind']=='long' and x['mode']=='error_after' and x['prefix']==32 and x['scope']=='novel':
                reduction=1-x['mean_cumulative_tokens']/ref['mean_cumulative_tokens'];d=x['metrics'];b=ref['metrics']
                supports=baseline_check['passed'] and x['cases']==12 and ref['cases']==12 and reduction>=.2 and d['psnr']>=b['psnr']-.3 and d['ssim']>=b['ssim']-.01 and d['mIoU']>=b['mIoU']-.01 and d['T_mIoU']>=b['T_mIoU']-.01
                lines.append(f"- 阈值{x['threshold']:g}：Token减少{reduction:.1%}，Novel ΔPSNR={d['psnr']-b['psnr']:+.4f}dB；满足上述探索性判据：{supports}。")
    (R/'run/RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
    # Scientific figures are standalone artifacts; no frontend visualization.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for mode in ['error_after','error_before','geometry','random','all']:
        a=sorted([x for x in rows if x['kind']=='long' and x['mode']==mode and x['prefix']==32 and x['scope']=='novel'],key=lambda x:x['mean_cumulative_tokens'])
        if a:
            axs[0].plot([x['mean_cumulative_tokens'] for x in a],[x['metrics']['psnr'] for x in a],'o-',label=mode)
            axs[1].plot([x['mean_cumulative_tokens'] for x in a],[100*x['metrics']['mIoU'] for x in a],'o-',label=mode)
    axs[0].set_ylabel('Novel PSNR (dB)');axs[1].set_ylabel('Novel mIoU (%)')
    for ax in axs:ax.set_xlabel('Mean cumulative scene tokens (32 contexts)');ax.grid(alpha=.3);ax.legend()
    fig.tight_layout();fig.savefig(R/'run/quality_memory.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for mode in ['all','error_after','error_before','geometry','random']:
        x=[v for v in traces if v['kind']=='long' and v['mode']==mode and v['prefix']==32 and (v['threshold']==.75 or mode=='all')]
        if x:
            frames=sorted(set(v['frame'] for v in x));ax.plot([i+1 for i in frames],[np.mean([v['cumulative_tokens'] for v in x if v['frame']==i]) for i in frames],label=mode)
    ax.set_xlabel('Context frame');ax.set_ylabel('Mean cumulative scene tokens');ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(R/'run/memory_growth.png',dpi=180);plt.close(fig)
    (R/'run/COMPLETE.json').write_text(json.dumps(dict(status=summary['status'],long_expected_cases=156,short_expected_cases=9300,capacity_failures=len(failures),training_updates=0,summary='SUMMARY.json',report='RESULTS_ZH.md'),indent=2)+'\n')
    print(json.dumps(dict(status=summary['status'],groups=len(rows),failures=len(failures)),indent=2))
if __name__=='__main__':main()
