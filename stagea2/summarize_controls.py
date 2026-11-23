"""Only summarize completed controlled runs; never convert pending jobs to evidence."""
import json
from pathlib import Path
import numpy as np
from stagea2.analyze import readcsv,write,csvwrite
from stagea2.statistics import ci_rooms,regression,bh,probe

def summarize(run):
    run=Path(run);assert json.loads((run/'GPU_COMPLETE.json').read_text())['status']=='PASSED'
    raw=readcsv(run/'CONTROL_RESULTS.csv');cfg=json.loads((run/'run_config.json').read_text());index={(r['id'],r['arm'],int(r['step'])):r for r in raw}
    comparisons=[('D0_single64','D1_independent64'),('D2_single96','D3_independent96'),('D0_single64','D2_single96'),('D1_independent64','D3_independent96'),('K64','R64'),('K64','G96_full'),('K64','G96_matched'),('D0_single64','S_shared64')]
    output=[]
    for step in [0,16,64]:
        for a,b in comparisons:
            differences=[dict(room=t['room'],gain=float(index[t['id'],a,step]['rgb_mse'])-float(index[t['id'],b,step]['rgb_mse'])) for t in cfg['targets']]
            output.append(dict(step=step,reference=a,intervention=b,**ci_rooms(differences,'gain')))
    write(run/'CONTROL_SUMMARY.json',output)
    # Exact shared-condition null is tested on saved heldout images, not inferred
    # from small mean differences.
    equality=[]
    for t in cfg['targets']:
        folder=run/'gpu'/t['id']
        for step in [0,16,64]:
            a=np.load(folder/f'D0_single64_step{step:02d}.npz');b=np.load(folder/f'S_shared64_step{step:02d}.npz')
            equality.append(dict(id=t['id'],step=step,max_rgb_abs=float(np.max(np.abs(a['rgb'].astype(float)-b['rgb'].astype(float)))),max_gs_abs=float(np.max(np.abs(a['local_gaussians']-b['local_gaussians'])))))
    csvwrite(run/'SHARED_CONDITION_NULL.csv',equality)
    cpu=readcsv(Path(cfg['cpu_analysis'])/'TOKEN_METRICS_AND_GAINS_62.csv');dense={r['id']:r for r in readcsv(run/'DENSE_METRICS_112.csv')};joined=[]
    numeric=['baseline_rgb_mse','context_texture_gradient','log_context_mass','log_pixels','effective_gs','delta_T','delta_G','relative_gain','coverage_gap_proxy']
    for r in cpu:
        d=dense[r['id']]
        if d.get('pred_structural_proxy') and d.get('oracle_structural_proxy'):
            joined.append(dict(id=r['id'],room=r['room'],**{k:float(r[k]) for k in numeric},pred_dense_structure=float(d['pred_structural_proxy']),oracle_dense_structure=float(d['oracle_structural_proxy']),pred_depth_edge=float(d['pred_depth_edge_mass']),oracle_depth_edge=float(d['oracle_depth_edge_mass']),pred_context_texture=float(d['pred_context_texture']),pred_log_context_mass=float(np.log1p(float(d['pred_context_mass']))),pred_effective_gs=float(d['pred_effective_gs'])))
    csvwrite(run/'DENSE_JOINED_GAINS.csv',joined)
    tests=[];controls=['baseline_rgb_mse','context_texture_gradient','log_context_mass','log_pixels','effective_gs','coverage_gap_proxy']
    for f in ['pred_dense_structure','oracle_dense_structure']:
        for y in ['delta_T','relative_gain']:tests.append(regression(joined,f,y,controls))
    bh(tests);write(run/'DENSE_CONDITIONAL.json',tests)
    write(run/'DENSE_GEOMETRY_AGREEMENT.json',dict(tokens=len(joined),rooms=len({r['room'] for r in joined}),pearson_structure=float(np.corrcoef([r['pred_dense_structure'] for r in joined],[r['oracle_dense_structure'] for r in joined])[0,1]),limitation='Visible first-hit GT depth, noisy normals, no mesh or hidden-layer truth; attribution depends on predicted versus GT cameras'))
    write(run/'DENSE_LOSO.json',probe(joined,['pred_context_texture','pred_log_context_mass','pred_effective_gs','pred_dense_structure','pred_depth_edge']))
    (run/'GPU_RESULTS.md').write_text('# Stage A2 补充探针完成\n\n实际数值见 CONTROL_SUMMARY.json、DENSE_CONDITIONAL.json 和 DENSE_LOSO.json。8个Token/8房间为预定诊断样本，不能代替独立确认集。四组5568个参数，但可达函数空间不同；同名2-Token仅对最终descriptor分支，不重放Token交互Decoder。\n')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);summarize(p.parse_args().run)
