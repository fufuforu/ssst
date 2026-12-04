"""CPU-only paired summary after both 1860 dual-mode evaluations succeed."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent
BASE=Path('/space/mawb/streamvggt_2view_a2causal_siu3r1860_eval_20261204_v1/run/COMPLETE.json')
UPDATE=Path('/space/mawb/streamvggt_2view_a2causal_gsaware_siu3r1860_eval_20261204_v1/run/COMPLETE.json')

def compare(a,b):
    assert a['status']==b['status']=='COMPLETED' and a['windows']==b['windows']==1860
    assert a['protocol']==b['protocol']=='user_selected_all6_approx_S2GS_protocol_v4'
    assert a['training_updates']==b['training_updates']==4172
    rows=[]
    for mode in ['online','final_scene']:
        for scope in ['context2','novel4','all_target6']:
            left=a['by_rendering_mode'][mode][scope];right=b['by_rendering_mode'][mode][scope]
            assert left['objects']==right['objects']
            for metric in ['psnr','ssim','mIoU','T_mIoU','T_SR','foreground_void_fraction']:
                l,r=left[metric],right[metric]
                rows.append(dict(mode=mode,scope=scope,metric=metric,baseline=l,gsaware_update=r,delta=r-l if l is not None and r is not None else None))
    return dict(status='COMPLETED',windows=1860,training_updates_each=4172,rows=rows,
        diagnostics=dict(baseline=a['diagnostics'],gsaware_update=b['diagnostics']),
        caveat='Same understanding/recipe/initial common weights. Difference is full GS-aware bidirectional memory update; no module ablations.')

def main():
    result=compare(json.loads(BASE.read_text()),json.loads(UPDATE.read_text()))
    (R/'COMPARISON.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 新基线与GS-aware更新版：双模式1860窗口对比','', '| 渲染 | 范围 | 指标 | 新基线 | 更新版 | 差值 |','|---|---|---|---:|---:|---:|']
    for row in result['rows']:
        f=100 if row['metric'] in ['mIoU','T_mIoU','T_SR','foreground_void_fraction'] else 1
        values=['undefined' if row[k] is None else f'{row[k]*f:.5f}' for k in ['baseline','gsaware_update','delta']]
        lines.append('| '+row['mode']+' | '+row['scope']+' | '+row['metric']+' | '+' | '.join(values)+' |')
    lines+=['','IoU、T-SR及void以百分数显示，差值单位为百分点；PSNR为dB，SSIM为原值。Local mask/class/ID诊断原始分子分母见COMPARISON.json。']
    (R/'COMPARISON_ZH.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
