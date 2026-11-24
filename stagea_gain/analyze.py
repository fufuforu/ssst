"""Room-paired evidence, separate full-cohort quality from sampled mechanism scope."""
import argparse
from pathlib import Path
import numpy as np
from stagea_gain.common import *

def ci(d):
    d=np.asarray(d,float);rng=np.random.default_rng(20261124);boot=rng.choice(d,(5000,len(d))).mean(1)
    return dict(rooms=len(d),mean=float(d.mean()),median=float(np.median(d)),ci95=np.quantile(boot,[.025,.975]).tolist())

def paired(rows,metrics):
    index={(r['arm'],r['window']):r for r in rows};windows=sorted({r['window'] for r in rows});out=[]
    for a,b in [('A1','A0'),('A2','A0'),('A2','A1')]:
        for metric in metrics:
            per={}
            for w in windows:
                x=index[(a,w)];y=index[(b,w)];v=x.get(metric);u=y.get(metric)
                if v is None or u is None or not np.isfinite(float(v)) or not np.isfinite(float(u)):continue
                per.setdefault(x['room'],[]).append(float(v)-float(u))
            if not per:continue
            out.append(dict(comparison=a+'-'+b,metric=metric,windows=sum(map(len,per.values())),**ci([np.mean(v) for v in per.values()])))
    return out

def global_scores(out):
    rows=[];index={}
    for arm,spec in SPECS.items():
        rr=csvread(spec['scores']);rr=[r for r in rr if r.get('arm')=='B1' and r['split']=='novel'];assert len(rr)==7440
        mm={}
        for r in rr:
            key=(r['window'],str(r['frame']));mm[key]=r
            if arm=='A0':index[key]=r
            else:assert key in index
        assert mm.keys()==index.keys()
        for w in sorted({r['window'] for r in rr}):
            part=[r for r in rr if r['window']==w];rows.append(dict(arm=arm,window=w,room=part[0]['room'],**{k:float(np.mean([float(r[k]) for r in part])) for k in ['psnr','ssim','lpips','absrel','rmse']}))
    result=paired(rows,['psnr','ssim','lpips','absrel','rmse']);write(out/'FULL_COHORT_PAIRED.json',result);csvwrite(out/'FULL_COHORT_WINDOWS.csv',rows)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=RUN/'cpu_reuse16/GEOMETRY_WINDOWS.csv');p.add_argument('--out',type=Path,default=RUN/'reports');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    quality=global_scores(a.out);rows=csvread(a.input)
    for r in rows:
        for k,v in list(r.items()):
            if k in ['arm','room','window','cache_source']:continue
            r[k]=float(v) if v else None
    shared=set.intersection(*[set(r) for r in rows]);metrics=[k for k in sorted(shared) if k not in ['arm','room','window','index','tokens','gs','surface_voxels','surface_context_voxels','cache_source']]
    result=paired(rows,metrics);write(a.out/'MECHANISM_PAIRED.json',result)
    means={arm:{k:float(np.mean([np.mean([r[k] for r in rows if r['arm']==arm and r['room']==room and r[k] is not None]) for room in sorted({r['room'] for r in rows if r['arm']==arm})])) for k in metrics if all(r[k] is not None for r in rows if r['arm']==arm)} for arm in SPECS};write(a.out/'MECHANISM_MEANS.json',means)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels=[('anchor_coverage_05cm','Visible GT covered within5cm'),('gs_to_surface_m_mean','GS -> observed GT mean(m)'),('token_dispersion_unbiased_m_mean','Within-Token spread(m)'),('token_dispersion_per_knn6_spacing_mean','Spread / sixth-neighbor spacing'),('overlap_and_similar_dc_fraction','Overlap + similar color proxy'),('equal1024_anchor_coverage_05cm','Coverage with1024 anchors')]
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,(key,label) in zip(axes.flat,panels):
        ax.bar(range(3),[means[a][key] for a in SPECS]);ax.set_xticks(range(3),list(SPECS));ax.set_title(label)
    fig.suptitle(f"{len(rows)//3} windows / {len({r['room'] for r in rows})} rooms; room-equal summaries");fig.tight_layout();fig.savefig(a.out/'GEOMETRY_REUSE16.png',dpi=160);plt.close(fig)
    text=['# 更多Token的收益：当前已完成分析',f"全局质量使用1860窗口/142物理房间；机制图{len(rows)//3}窗口/{len({r['room'] for r in rows})}房间。两者范围不能混合；贡献与ESS只按当前CSV实际存在字段报告。",'|指标|A0|A1|A2|','|---|---:|---:|---:|']
    for key,_ in panels:text.append('|'+key+'|'+'|'.join(f'{means[a][key]:.7g}' for a in SPECS)+'|')
    text+=['几何单位全部为米；GT为多视角depth可见首表面，未假装拥有完整Mesh。法向在断层与无效邻居处剔除。Token spread用ddof1，并与共同的六近邻anchor间距归一化结果并列；不能把更小Token支持自然带来的spread下降当作因果机制。','Anchor覆盖同时报告2/5/10cm与同1024点子采样；空间重复为中心距离、Gaussian协方差重叠+DC颜色接近候选，不能直接当成删除安全性或真正可替代基元。','逐房间配对CI见MECHANISM_PAIRED.json和FULL_COHORT_PAIRED.json；单训练种子和参数/attention/RNG/输出头宽度变化均保留。新的分析只读，不优化任何模型/GS，不将TTO混入三个checkpoint。']
    (a.out/'CURRENT_RESULTS.md').write_text('\n\n'.join(text)+'\n')
    print('Report written: '+str(a.out))
if __name__=='__main__':main()
