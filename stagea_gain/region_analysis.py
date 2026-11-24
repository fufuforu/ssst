"""Room-clustered associations; GT strata never use intervention outcomes."""
import csv
from pathlib import Path
import numpy as np
from stagea_gain.common import read,write,csvwrite
from stagea_gain.analyze import ci

def bh(results):
    order=sorted(range(len(results)),key=lambda i:results[i]['wild_p']);running=1.
    for rank in range(len(order),0,-1):
        j=order[rank-1];running=min(running,results[j]['wild_p']*len(order)/rank);results[j]['BH_q']=running

def conditional(rows):
    keys=['texture_gradient','depth_edge_fraction','normal_diversity','gt_depth_mean_m','A0_rgb_mse','A0_depth_absrel','A0_depth_coverage']
    keep=[r for r in rows if r['valid_depth_fraction']>=.5 and all(r[k] is not None for k in keys)]
    x=np.array([[r[k] for k in keys] for r in keep]);sd=np.maximum(x.std(0),1e-10);x=(x-x.mean(0))/sd;rooms=sorted({r['room'] for r in keep});group=np.array([rooms.index(r['room']) for r in keep]);xx=[];ys={}
    for room in range(len(rooms)):
        ids=group==room;xm=x[ids]-x[ids].mean(0);xx.append(xm.T@xm/ids.sum())
    xx=np.array(xx);total=xx.sum(0);inverse=np.linalg.pinv(total);results=[];rng=np.random.default_rng(20261124)
    picks=rng.multinomial(len(rooms),np.full(len(rooms),1/len(rooms)),size=2000);bootxx=np.einsum('br,rij->bij',picks,xx);binverse=np.linalg.pinv(bootxx);signs=rng.choice([-1.,1.],size=(2000,len(rooms)))
    for arm in ['A1','A2']:
        for target in ['rgb_gain','depth_gain']:
            y=np.array([r[arm+'_'+target] for r in keep]);xy=[]
            for room in range(len(rooms)):
                ids=group==room;xm=x[ids]-x[ids].mean(0);ym=y[ids]-y[ids].mean();xy.append(xm.T@ym/ids.sum())
            xy=np.array(xy);beta=inverse@xy.sum(0);bootxy=picks@xy;bootbeta=np.einsum('bij,bj->bi',binverse,bootxy)
            for j in range(3):
                ix=[i for i in range(len(keys)) if i!=j];null=np.zeros(len(keys));null[ix]=np.linalg.pinv(total[np.ix_(ix,ix)])@xy.sum(0)[ix];score=xy-np.einsum('rij,j->ri',xx,null);wild=(signs@score)@inverse.T
                p=float((1+(np.abs(wild[:,j])>=abs(beta[j])).sum())/(len(wild)+1))
                results.append(dict(arm=arm,target=target,feature=keys[j],adjustments=[k for k in keys if k!=keys[j]],coefficient_per_sd=float(beta[j]),ci95=np.quantile(bootbeta[:,j],[.025,.975]).tolist(),wild_p=p,tiles=len(keep),rooms=len(rooms),rank=int(np.linalg.matrix_rank(total)),scope='Room fixed-effects/equal-room weights; exploratory conditional association, not causal mediation'))
    bh(results);return results

def analyze(out):
    out=Path(out)
    with (out/'REGIONS.csv').open() as f:rows=list(csv.DictReader(f))
    textkeys=['room','window']
    for r in rows:
        for k,v in list(r.items()):
            if k not in textkeys:r[k]=float(v) if v else None
    groups=[];quadrants=[]
    for texture_threshold,edge_threshold in [(.04,.05),(.02,.02),(.08,.1)]:
        bins={}
        for r in rows:
            label='unknown_geometry' if r['valid_depth_fraction']<.5 else ('edge' if r['depth_edge_fraction']>edge_threshold else 'smooth')+('_high_texture' if r['texture_gradient']>texture_threshold else '_low_texture')
            for arm in ['A1','A2']:
                key=(arm,label,r['room']);stats=bins.setdefault(key,[[],[]]);stats[0].append(r[arm+'_rgb_gain'])
                if r[arm+'_depth_gain'] is not None:stats[1].append(r[arm+'_depth_gain'])
        for arm in ['A1','A2']:
            for label in sorted({k[1] for k in bins}):
                rr=[v for (a,l,room),v in bins.items() if a==arm and l==label];rgb=[np.mean(v[0]) for v in rr];depth=[np.mean(v[1]) for v in rr if v[1]]
                groups.append(dict(arm=arm,group=label,texture_threshold=texture_threshold,depth_edge_threshold=edge_threshold,tiles=sum(len(v[0]) for v in rr),rgb_gain=ci(rgb),depth_gain=ci(depth) if depth else None))
    for arm in ['A1','A2']:
        valid=[r for r in rows if r['valid_depth_fraction']>=.5];per={}
        for r in valid:
            label=('RGB+' if r[arm+'_rgb_gain']>0 else 'RGB-')+('/Depth+' if r[arm+'_depth_gain']>0 else '/Depth-');per.setdefault((r['room'],label),0);per[(r['room'],label)]+=1
        roomtotal={room:sum(r['room']==room for r in valid) for room in {r['room'] for r in valid}}
        for label in ['RGB+/Depth+','RGB+/Depth-','RGB-/Depth+','RGB-/Depth-']:
            quadrants.append(dict(arm=arm,label=label,room_fraction=ci([per.get((room,label),0)/count for room,count in roomtotal.items()]),scope='Raw sign only; not per-tile significance or a geometry/appearance causal label'))
    tests=conditional(rows);write(out/'CONDITIONAL_RELATIONS.json',tests);write(out/'COMMON_REGION_GROUPS.json',groups);write(out/'RGB_DEPTH_QUADRANTS.json',quadrants)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    selected=[r for r in groups if r['texture_threshold']==.04]
    for ax,arm in zip(axes,['A1','A2']):
        part=[r for r in selected if r['arm']==arm];v=[r['rgb_gain']['mean'] for r in part];bounds=np.array([[z-r['rgb_gain']['ci95'][0],r['rgb_gain']['ci95'][1]-z] for r,z in zip(part,v)]).T
        ax.bar(range(len(v)),v,yerr=bounds,capsize=3);ax.set_xticks(range(len(v)),[r['group'] for r in part],rotation=45,ha='right');ax.set_title(arm+' RGB MSE reduction; room95%CI');ax.axhline(0,color='grey')
    fig.tight_layout();fig.savefig(out/'COMMON_REGION_RGB_GAINS.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5));rng=np.random.default_rng(20261124);sample=rng.choice(len(rows),min(4000,len(rows)),replace=False)
    for ax,arm in zip(axes,['A1','A2']):
        rr=[rows[i] for i in sample if rows[i][arm+'_depth_gain'] is not None];ax.scatter([r[arm+'_depth_gain'] for r in rr],[r[arm+'_rgb_gain'] for r in rr],c=[r['depth_edge_fraction'] for r in rr],s=4,alpha=.4);ax.set(xlabel='Raw Depth MAE reduction(m)',ylabel='RGB MSE reduction',title=arm+'; color=GT depth-edge fraction');ax.axhline(0,color='gray');ax.axvline(0,color='gray')
    fig.tight_layout();fig.savefig(out/'RGB_DEPTH_GAIN_SCATTER.png',dpi=160);plt.close(fig)
    write(out/'ANALYSIS_COMPLETE.json',dict(status='REGIONAL_STATISTICS_COMPLETE',tiles=len(rows),rooms=len({r['room'] for r in rows}),tests=len(tests),features='Oracle GT Novel texture/depth; not inference features',tests_adjustment='BH across12 primary conditional tests',bootstrap_seed=20261124))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);analyze(p.parse_args().out)
