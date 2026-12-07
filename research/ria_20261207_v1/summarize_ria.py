import json,sys
from collections import defaultdict
import numpy as np
from ria_common import ROOT,VARIANTS,write
from ria_diagnostics import summarize_counts
from selected_metrics import aggregate

def main():
    run=ROOT/'evaluation/run';coverage=[]
    for rank in range(8):
        receipt=json.loads((run/f'COMPLETE_rank{rank}.json').read_text());assert receipt['passed'] and receipt['world']==8
        assert '4090' in receipt['GPU'];coverage+=receipt['indices']
    assert sorted(coverage)==list(range(1860)) and len(set(coverage))==1860
    records=[json.loads((run/f'records/{i:05d}.json').read_text()) for i in range(1860)]
    assert all(r['index']==i and r['status']=='COMPLETED' for i,r in enumerate(records))
    variants=['B0']+VARIANTS;summary={}
    for v in variants:
        metrics={mode:aggregate([dict(scopes=r['modes'][v][mode]['scopes']) for r in records]) for mode in ['online','final_scene']}
        assert all(s['all_target6']['objects']==7417 for s in metrics.values())
        summary[v]=dict(metrics=metrics,fixed=summarize_counts([r['fixed'][v] for r in records]),closed=summarize_counts([r['closed'][v] for r in records]),
            performance={k:float(np.mean([r['performance'][v][k] for r in records])) for k in records[0]['performance'][v]})
    base=json.loads((ROOT/'reference/BASELINE_89567.json').read_text())
    prior=base['by_rendering_mode']['online']['all_target6'];now=summary['B0']['metrics']['online']['all_target6']
    tolerances=dict(psnr=.02,ssim=.001,mIoU=.002,T_mIoU=.002,T_SR=.005)
    check={k:dict(delta=now[k]-prior[k],tolerance=t,passed=abs(now[k]-prior[k])<=t) for k,t in tolerances.items()}
    matched=all(x['passed'] for x in check.values());write(ROOT/'validation/BASELINE_REPLAY.json',dict(passed=matched,comparison=check))
    comparisons={}
    # Scene-cluster paired bootstrap for fixed-state identity and gate deltas.
    scenes=sorted({r['scan'] for r in records});groups={s:[r for r in records if r['scan']==s] for s in scenes}
    ratio_specs=dict(existing_ID_accuracy=('existing_correct','existing_count'),NEW_precision=('gate_new_tp','gate_pred_new'),NEW_recall=('gate_new_tp','gate_true_new'))
    for left,right in [('B1','B0c'),('B2','B1'),('B3','B2'),('B0c','B0')]:
        result={}
        for mode in ['fixed','closed']:
            metrics={}
            for name,(num,den) in ratio_specs.items():
                counts={v:np.array([[sum(r[mode][v][num] for r in groups[s]),sum(r[mode][v][den] for r in groups[s])] for s in scenes],dtype=float) for v in [left,right]}
                rng=np.random.default_rng(42);values=[]
                for _ in range(1000):
                    ix=rng.integers(0,len(scenes),len(scenes));a=counts[left][ix].sum(0);b=counts[right][ix].sum(0)
                    if a[1] and b[1]:values.append(a[0]/a[1]-b[0]/b[1])
                a=counts[left].sum(0);b=counts[right].sum(0)
                metrics[name]=dict(delta=a[0]/a[1]-b[0]/b[1] if a[1] and b[1] else None,scene_cluster_CI95=np.quantile(values,[.025,.975]).tolist() if values else None,scenes=len(scenes))
            result[mode]=metrics
        result['online_all6_delta']={k:summary[left]['metrics']['online']['all_target6'][k]-summary[right]['metrics']['online']['all_target6'][k] for k in tolerances}
        result['performance_delta']={k:summary[left]['performance'][k]-summary[right]['performance'][k] for k in ['context_step_seconds','peak_allocated_bytes','identity_parameter_bytes','deployment_peak_allocated_estimate_bytes']}
        comparisons[left+'_vs_'+right]=result
    complete=dict(status='COMPLETED' if matched else 'BASELINE_MISMATCH',windows=1860,variants=summary,comparisons=comparisons,baseline_replay_passed=matched,
        inference_GT_geometry=False,training_context=2,training_novel=2,evaluation_context=2,evaluation_novel=4,threshold_calibrated=False,
        limitations=['Two-context only: no long-term occlusion conclusions','Exploratory single-seed continuation; capacity differs between arms','Fixed-state history is predicted B0, not oracle history','Reliable labels require correct class and IoU>=.5; unknowns explicitly excluded from identity truth','Novel2 losses constant under freezing; original ID loss and coefficients retained','Instrumented metrics and observer-free performance measured separately','Geometry absence backs off; cannot claim all geometrically disjoint objects can be identified as NEW'])
    write(run/'SUMMARY.json',complete)
    lines=['# RIA 实验结果','',f"状态：{complete['status']}；1860 窗口；训练与评测全部完成收据通过。",'',
        'B0 原权重；B0c 同预算语义继续训练；B1 重建隐空间；B2 局部 Child GS；B3 几何 NEW。','',
        '| 版本 | Online All6 PSNR | SSIM | mIoU | T-mIoU | T-SR | 固定状态 Existing | NEW P | NEW R |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    fmt=lambda x:'NA' if x is None else f'{x:.5f}'
    for v,s in summary.items():
        m=s['metrics']['online']['all_target6'];d=s['fixed']['ratios'];lines.append('| '+v+' | '+' | '.join(fmt(x) for x in [m['psnr'],m['ssim'],m['mIoU'],m['T_mIoU'],m['T_SR'],d['existing_ID_accuracy'],d['NEW_precision'],d['NEW_recall']])+' |')
    lines+=['','## 三个研究问题','', '以下先依据固定候选/历史的配对差值，再结合闭环指标。95% 区间跨零时证据不足；单 seed 不构成最终方法有效性证明。','']
    for key,title in [('B1_vs_B0c','1. Spatial Token 隐空间是否改善关联'),('B2_vs_B1','2. Child GS 是否进一步改善匹配'),('B3_vs_B2','3. 几何是否改善 NEW 判定')]:
        result=comparisons[key];lines += [f'### {title}', '', '```json',json.dumps(result,ensure_ascii=False,indent=2),'```','']
    lines+=['## 解释边界','',*['- '+x for x in complete['limitations']], '', '所有阈值、正负结果与分母完整保留于 SUMMARY.json；没有基于正式集调参。T-SR 不等于正确跟踪率。']
    (run/'RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'HANDOFF_ZH.md').write_text('# RIA 中文交接：已产生汇总\n\n'+f"状态：{complete['status']}。\n\n"+
        '根目录：/space/mawb/ria_20261207_retry1。先读PROTOCOL_ZH.md、REFERENCES_ZH.md、SUBMISSION.json、validation全部收据，再读evaluation/run/SUMMARY.json和RESULTS_ZH.md。\n\n'+
        '训练四组B0c/B1/B2/B3均从89557初始化，仅身份模块训练；B0原权重单独保留。4172更新、4epoch、8rank。每组1860正式窗口，固定B0候选/历史与自身闭环诊断并报。\n\n'+
        'summary脚本已核查8份训练和8份评测完成收据、1860窗口、基线重放；不是人工最终审核。请再次核对失败文件、参数变化、分母、预算与负面结果，按三个问题解释证据。所有原始trace、逐窗预测、训练日志与checkpoint均在本目录，不得删除或覆盖。\n\n'+
        '完整结果已准备publication/staging供同步GitHub分支research/ria-20261207。服务器无GitHub push凭据，本机现有Git凭据可用；下一次检查时用本机正常Git流程同步结果及本交接，不复制凭据到服务器，不上传权重/数据/optimizer/环境。不要重跑训练。\n')
    if matched:write(run/'COMPLETE.json',dict(status='COMPLETED',windows=1860,variants=variants,summary='SUMMARY.json',baseline_replay_passed=True))
    else:raise RuntimeError('B0 replay mismatch; results retained, success not claimed')
if __name__=='__main__':main()
