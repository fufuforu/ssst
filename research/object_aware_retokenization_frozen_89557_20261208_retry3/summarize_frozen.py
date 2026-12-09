from pathlib import Path
from collections import defaultdict
import json,hashlib,sys
import numpy as np
R=Path(__file__).resolve().parent
LABELS=['R0','R1','R2','R3','R1_at_R2_weights','R3_at_R2_weights']
def mean(v):
    v=[x for x in v if x is not None]
    return float(np.mean(v)) if v else None
def aggregate(ms):
    n=sum(m['num_GT_objects'] for m in ms)
    return dict(psnr=mean([v for m in ms for v in m['rgb']['psnr']]),ssim=mean([v for m in ms for v in m['rgb']['ssim']]),lpips=mean([v for m in ms for v in m['rgb']['lpips']]),mIoU=mean([f['mIoU18'] for m in ms for f in m['semantic_frames']]),T_mIoU=sum(m['T_mIoU_sum'] for m in ms)/n if n else None,T_SR=sum(m['T_SR_sum'] for m in ms)/n if n else None)
def bootstrap(deltas,scenes):
    groups=defaultdict(list)
    for d,s in zip(deltas,scenes):groups[s.split('_')[0]].append(d)
    arrays=[np.array(v) for v in groups.values()];rng=np.random.default_rng(42);boot=[]
    for _ in range(2000):boot.append(float(np.concatenate([arrays[i] for i in rng.integers(0,len(arrays),len(arrays))]).mean()))
    return dict(physical_scene_clusters=len(groups),pairs=len(deltas),mean_delta=mean(deltas),bootstrap95=[float(x) for x in np.quantile(boot,[.025,.975])],resamples=2000,seed=42,single_training_seed=True)
def main():
    cases={};rows=[];hashes={};frozen_receipts=[]
    for arm in ['R0','R1','R2','R3']:
        complete=json.loads((R/'run'/arm/'COMPLETE.json').read_text());assert complete['status']=='COMPLETED'
        assert complete['updates']==(0 if arm in ['R0','R1'] else 4172)
        if arm in ['R2','R3']:
            assert complete['original_parameters_bitwise_unchanged']
            for rank in range(8):
                g=json.loads((R/'validation'/arm/f'GATE_rank{rank}.json').read_text());assert g['passed'] and g['original_parameters_bitwise_unchanged']
                d=json.loads((R/'run'/arm/f'TRAIN_COMPLETE_rank{rank}.json').read_text());assert d['passed'] and d['original_parameters_bitwise_unchanged']
                frozen_receipts.append(dict(arm=arm,rank=rank,baseline_digest=d['baseline_digest']))
        for rank in range(8):
            receipt=json.loads((R/'evaluation'/arm/f'COMPLETE_rank{rank}.json').read_text());assert receipt['passed'] and receipt['cases']==len(range(rank,1860,8))
        for label in [arm]+(['R1_at_R2_weights','R3_at_R2_weights'] if arm=='R2' else []):
            reports=[]
            for i in range(1860):
                p=R/'evaluation'/arm/f'{i:05d}_{label}.json';raw=p.read_bytes();d=json.loads(raw)
                assert d['status']=='COMPLETED' and d['arm']==label and d['sequence']['source_index']==i
                reports.append(d);hashes[str(p.relative_to(R))]=hashlib.sha256(raw).hexdigest()
            cases[label]=reports
    # Original predictors/OME/decoder are frozen: selection under R2 weights
    # must exactly reproduce standalone R1. This is now a strict global test.
    for a,b in zip(cases['R1'],cases['R1_at_R2_weights']):
        assert a['metrics']==b['metrics'],'Frozen R1 predictions changed under R2 checkpoint'
        assert [x['cumulative_tokens'] for x in a['frames']]==[x['cumulative_tokens'] for x in b['frames']]
    for label,reports in cases.items():
        frames=[x for d in reports for x in d['frames']];last=[d['frames'][-1] for d in reports];objects=[o for f in frames for o in f['objects']]
        resources=dict(mean_tokens=mean([f['cumulative_tokens'] for f in last]),mean_gaussians=mean([f['gaussians'] for f in last]),mean_scene_MiB=mean([f['scene_storage_bytes']/2**20 for f in last]),mean_KV_MiB=mean([f['backbone_KV_bytes']/2**20 for f in last]),mean_step_ms=1000*mean([f['step_seconds'] for f in frames]),mean_step_without_coverage_audit_ms=1000*mean([f['step_without_coverage_audit_seconds'] for f in frames]),max_allocated_GiB=max(f['peak_allocated_bytes'] for f in frames)/2**30,max_reserved_GiB=max(f['peak_reserved_bytes'] for f in frames)/2**30,object_observations=len(objects),fallback_objects=sum('fallback' in o for o in objects),mean_anchor_coverage=mean([o.get('support_coverage_fraction') for o in objects]),mean_decoded_coverage=mean([o.get('decoded_source_support_coverage') for o in objects]))
        for scope in ['online_context','final_context','novel','online_all','final_all']:
            rows.append(dict(arm=label,scope=scope,cases=1860,metrics=aggregate([d['metrics'][scope] for d in reports]),**resources))
    baseline=json.loads((R/'reference/BASELINE_89567.json').read_text())['by_rendering_mode']['online']['all_target6']
    replay=next(x for x in rows if x['arm']=='R0' and x['scope']=='online_all')['metrics'];tol=dict(psnr=.02,ssim=.001,mIoU=.002,T_mIoU=.002,T_SR=.005)
    delta={k:replay[k]-baseline[k] for k in tol};replay_check=dict(passed=all(abs(delta[k])<=tol[k] for k in tol if k!='ssim'),original_tolerance_passed=all(abs(delta[k])<=tol[k] for k in tol),SSIM_nonblocking_by_user=True,SSIM_warning=abs(delta['ssim'])>tol['ssim'],delta=delta,tolerances=tol)
    comparisons=[]
    for left,right,exact in [('R2','R1',True),('R3_at_R2_weights','R2',False),('R3','R2',False),('R2','R0',False),('R3','R0',False)]:
        ds=defaultdict(list);scenes=[];mismatches=[]
        for a,b in zip(cases[left],cases[right]):
            x=a['frames'][-1]['cumulative_tokens'];y=b['frames'][-1]['cumulative_tokens'];mismatches.append(abs(x-y)/max(y,1))
            if exact and x!=y:continue
            am=aggregate([a['metrics']['novel']]);bm=aggregate([b['metrics']['novel']]);scenes.append(a['sequence']['scene'])
            for k in am:
                if am[k] is not None and bm[k] is not None:ds[k].append(am[k]-bm[k])
        comparisons.append(dict(left=left,right=right,exact_budget_required=exact,pairs=len(scenes),total_pairs=1860,exact_budget_pairs=sum(v==0 for v in mismatches),max_budget_mismatch_fraction=max(mismatches),mean_Novel_delta={k:mean(v) for k,v in ds.items()},Novel_PSNR_cluster_bootstrap=bootstrap(ds['psnr'],scenes) if scenes else None))
    history=[]
    for label in ['R2','R3','R3_at_R2_weights']:
        reports=cases[label]
        history.append(dict(arm=label,full_OME_before={k:mean([x for d in reports for x in d['history_before_compression'][k]]) for k in ['psnr','ssim','lpips']},after={k:mean([x for d in reports for x in d['history_after_compression'][k]]) for k in ['psnr','ssim','lpips']}))
    result=dict(status='COMPLETED' if replay_check['passed'] else 'BASELINE_MISMATCH',initialization_job=89557,initialization_step=4172,original_model_training_updates=0,new_module_updates=dict(R0=0,R1=0,R2=4172,R3=4172),original_parameters_bitwise_unchanged=True,original_R1_at_R2_weights_bitwise_equal=True,baseline_replay=replay_check,report_count=len(hashes),rows=rows,comparisons=comparisons,history=history,frozen_receipts=frozen_receipts,single_seed=42,long_evaluation=False)
    out=R/'results';out.mkdir(exist_ok=True)
    (out/'SUMMARY.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');(out/'REPORT_SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    lines=['# 冻结89557：Object-aware Retokenization结果','', '原重建、理解、相机/深度、Explicit ID、原OME及Gaussian Decoder全部冻结，原模型训练更新0。只有新增融合副本和Anchor Query在R2/R3各训练4172步。Decoder/Renderer保留向新模块的反向路径。', '',f"原89567重放：{replay_check['passed']}。R1在R2权重下与独立R1逐窗口质量指标完全一致：通过。",'', '|组别|范围|PSNR↑|SSIM↑|LPIPS↓|mIoU %↑|T-mIoU %↑|T-SR %↑|Token|GS|场景 MiB|step ms（扣覆盖诊断）|allocated峰值 GiB|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in rows:
        m=x['metrics'];fmt=lambda k:'NA' if m[k] is None else f'{100*m[k]:.4f}'
        lines.append(f"|{x['arm']}|{x['scope']}|{m['psnr']:.5f}|{m['ssim']:.6f}|{m['lpips']:.6f}|{fmt('mIoU')}|{fmt('T_mIoU')}|{fmt('T_SR')}|{x['mean_tokens']:.2f}|{x['mean_gaussians']:.1f}|{x['mean_scene_MiB']:.3f}|{x['mean_step_without_coverage_audit_ms']:.2f}|{x['max_allocated_GiB']:.3f}|")
    lines+=['','## 同预算重新表征、动态容量和全预算质量对照','', '配对均值正值表示左侧指标更高；LPIPS越低越好。严格预算比较只纳入Token完全一致的窗口，所有未匹配窗口数量明确报告。R2与R1共用冻结前端和预算探针，新增融合参数不会改变R1分数/预算。']
    for c in comparisons:lines.append('- '+json.dumps(c,ensure_ascii=False))
    lines+=['','## 历史视角压缩前后重建','', '同一当前前端及原冻结OME未压缩参考，对照重新表征后的Context0回渲；仅诊断，不影响场景更新。']
    for h in history:lines.append('- '+json.dumps(h,ensure_ascii=False))
    lines+=['','## 物体容量与覆盖','']
    for x in rows:
        if x['scope']=='novel':lines.append(f"- {x['arm']}：Token={x['mean_tokens']:.2f}，物体观察数={x['object_observations']}，回退数={x['fallback_objects']}，Anchor覆盖={x['mean_anchor_coverage']}，实际解码覆盖={x['mean_decoded_coverage']}。")
    lines+=['','## 解释边界','', '- 用户明确接受原基线的小幅SSIM重放偏差；SSIM保留原阈值及差值记录但不阻断。passed表示其余门禁通过，不等同所有旧容差均通过。比较优先使用本轮同硬件R0；不把偏差自动归因于硬件。', '- 单一训练seed、2Context；不能推断长程稳定性或套用32帧成功标准。','- R0/R1无新增模块可训练，使用同一89557冻结权重；R2/R3的收益只能来自新增模块及其渲染监督训练，仍不是无训练算法的等价比较。','- 原OME不更新，新融合是独立参数副本；原模型逐位冻结收据齐全。理解Mask Loss按原协议保留，但其既有几何梯度隔离不放宽，不能强迫它训练被冻结的理解参数。','- R1保留新ID/Stuff/模糊成员，属于满足本轮约束的补充筛选对照。旧冻结Error-After指标仅历史参考。','- CUDA峰值含覆盖审计workspace；Token/场景压缩不代表整体显存同比缩小。step含原OME预算探针。','- bootstrap按physical scene聚类；只反映评测采样不确定性，不包含训练seed变化。','- T-SR为原可见帧非空指标，不等同正确跟踪率。']
    (out/'RESULTS_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for x in rows:
        if x['scope']=='novel':
            for a,k in zip(ax,['psnr','lpips']):a.scatter(x['mean_tokens'],x['metrics'][k]);a.annotate(x['arm'],(x['mean_tokens'],x['metrics'][k]),fontsize=8)
    for a in ax:a.set_xlabel('Mean cumulative scene tokens');a.grid(alpha=.3)
    ax[0].set_ylabel('Novel PSNR');ax[1].set_ylabel('Novel LPIPS');fig.tight_layout();fig.savefig(out/'quality_tokens.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for label in ['R2','R3','R3_at_R2_weights']:
        obj=[o for d in cases[label] for f in d['frames'] for o in f['objects'] if 'fallback' not in o]
        if obj:ax.scatter([o['occupied_voxels'] for o in obj],[o['output_tokens'] for o in obj],s=4,alpha=.2,label=label)
    ax.set_xlabel('Distinct occupied support voxels per object');ax.set_ylabel('Output object tokens');ax.legend();ax.grid(alpha=.3);fig.tight_layout();fig.savefig(out/'object_capacity.png',dpi=180);plt.close(fig)
    (out/'COMPLETE.json').write_text(json.dumps(dict(status=result['status'],report_count=len(hashes),original_model_updates=0,new_module_updates_per_arm=4172),indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],reports=len(hashes),comparisons=comparisons),indent=2))
if __name__=='__main__':main()
