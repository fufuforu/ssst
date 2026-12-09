import json
import numpy as np
from common import ROOT,VARIANTS,write
from selected_metrics import aggregate
from ria_diagnostics import summarize_counts
def main():
    result={};allrecords={}
    for v in VARIANTS:
        run=ROOT/'evaluation/run'/v;coverage=[];hardware=[]
        train=json.loads((ROOT/f'run/{v}/COMPLETE.json').read_text());assert train['updates']==(0 if v=='U0' else 500)
        for k in range(8):
            r=json.loads((run/f'COMPLETE_rank{k}.json').read_text());assert r['passed'];coverage+=r['indices'];hardware.append(r['GPU'])
        assert sorted(coverage)==list(range(1860)) and len(set(coverage))==1860
        rows=[json.loads((run/f'records/{i:05d}.json').read_text()) for i in range(1860)];assert all(x['index']==i and x['status']=='COMPLETED' for i,x in enumerate(rows));allrecords[v]=rows
        metrics={mode:aggregate([dict(scopes=x['modes'][mode]['scopes']) for x in rows]) for mode in ['online','final_scene']}
        for mode in metrics:
            for scope in metrics[mode]:
                metrics[mode][scope]['lpips']=float(np.mean([f['lpips'] for x in rows for f in x['modes'][mode]['scopes'][scope]['rgb_frames']]))
        counts={k:sum(x['local'][k] for x in rows) for k in rows[0]['local']}
        ratio=lambda a,b:counts[a]/counts[b] if counts[b] else None
        local=dict(counts=counts,ratios=dict(candidate_GT_recall=ratio('candidate_recalled','gt_objects'),kept_GT_recall=ratio('kept_recalled','gt_objects'),class_accuracy=ratio('class_correct','positive_queries'),reliable_Query_fraction=ratio('reliable_kept','kept_queries'),positive_mask_IoU=ratio('mask_iou_sum','mask_iou_count'),GT_best_mask_IoU=ratio('GT_best_mask_iou_sum','gt_objects')))
        result[v]=dict(metrics=metrics,local=local,identity=summarize_counts([x['identity'] for x in rows]),performance={k:float(np.mean([x['performance'][k] for x in rows])) for k in rows[0]['performance']},GPU_types=sorted(set(hardware)))
    gpu_sets=[x['GPU_types'] for x in result.values()];assert all(x==gpu_sets[0] for x in gpu_sets),'Hardware differs; do not claim matched performance'
    ci={};keys=list(result['U0']['local']['counts'])
    for left,right in [('U1','U0'),('U2','U1'),('U3','U2')]:
        scenes=sorted({x['scan'].split('_')[0] for x in allrecords[left]});counts={}
        for v in [left,right]:
            counts[v]=np.array([[sum(x['local']['candidate_recalled'] for x in allrecords[v] if x['scan'].split('_')[0]==s),sum(x['local']['gt_objects'] for x in allrecords[v] if x['scan'].split('_')[0]==s)] for s in scenes],dtype=float)
        rng=np.random.default_rng(42);deltas=[]
        for _ in range(1000):
            ix=rng.integers(0,len(scenes),len(scenes));a=counts[left][ix].sum(0);b=counts[right][ix].sum(0)
            if a[1] and b[1]:deltas.append(a[0]/a[1]-b[0]/b[1])
        ci[left+'_vs_'+right]=dict(candidate_recall_delta=result[left]['local']['ratios']['candidate_GT_recall']-result[right]['local']['ratios']['candidate_GT_recall'],physical_scene_CI95=np.quantile(deltas,[.025,.975]).tolist(),physical_scenes=len(scenes),local_deltas={k:result[left]['local']['ratios'][k]-result[right]['local']['ratios'][k] if result[left]['local']['ratios'][k] is not None and result[right]['local']['ratios'][k] is not None else None for k in result[left]['local']['ratios']})
    write(ROOT/'results/SUMMARY.json',dict(status='COMPLETED',windows=1860,variants=result,comparisons=ci,seed=42,training_updates_per_variant=dict(U0=0,U1=500,U2=500,U3=500),oracle_diagnostics=False,limitations=['Single seed and2Context; no long sequence inference','Generated source-supported labels use current GT only in existing loss, not inference','Candidate recall requires predicted class and IoU>=.5; unknowns separate','Actual inference memory is measured one variant per process','RGB geometry frozen; quality may change through semantic routing of frozenOME','No retokenization integration']))
    lines=['# 历史重建辅助当前物体理解：U系列正式结果','','|版本|PSNR|SSIM|LPIPS|mIoU|T-mIoU|T-SR|GT候选召回|可靠Query比例|局部Mask IoU|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    fmt=lambda x:'NA' if x is None else f'{x:.5f}'
    for v,x in result.items():
        m=x['metrics']['online']['all_target6'];l=x['local']['ratios'];lines.append('| '+v+' | '+' | '.join(fmt(t) for t in [m['psnr'],m['ssim'],m['lpips'],m['mIoU'],m['T_mIoU'],m['T_SR'],l['candidate_GT_recall'],l['reliable_Query_fraction'],l['positive_mask_IoU']])+' |')
    lines+=['','## 三个研究问题','', '以下比较按U1-U0、U2-U1、U3-U2解释；只有候选召回、局部Mask与类别可靠性有一致改善时，才视为当前物体理解的证据。仅最终ID指标变化不足以证明该目标。','', '```json',json.dumps(ci,ensure_ascii=False,indent=2),'```','', '完整正负结果、遗漏/合并/碎片化、NEW P/R和开销均见SUMMARY.json。物理场景聚类区间、单seed和两帧范围需要保留，正式集不用于调参。']
    (ROOT/'results/RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'results/COMPLETE.json',dict(status='COMPLETED',variants=VARIANTS,windows=1860,train_updates_per_variant=dict(U0=0,U1=500,U2=500,U3=500)))
if __name__=='__main__':main()
