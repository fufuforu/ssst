"""Finish the sealed, read-only diagnostic chain and produce seven-axis figures."""
import subprocess,sys
import numpy as np
from stagea_gain.common import *

def main():
    assert read(RUN/'gpu/COMPLETE.json')['parameter_updates']==0
    assert read(RUN/'regions_full/ANALYSIS_COMPLETE.json')['rooms']==142
    out=RUN/'reports_complete';out.mkdir(exist_ok=False)
    subprocess.run([sys.executable,'-m','stagea_gain.analyze','--input',str(RUN/'gpu/GEOMETRY_AND_UTILIZATION.csv'),'--out',str(out)],check=True)
    means=read(out/'MECHANISM_MEANS.json')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys=['novel_gs_ess_fraction','novel_gs_effective_relative_fraction','novel_contribution_weighted_surface_distance_m','novel_contribution_weighted_redundancy','novel_mean_alpha','novel_valid_gt_mean_alpha']
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,key in zip(axes.flat,keys):ax.bar(list(SPECS),[means[a][key] for a in SPECS]);ax.set_title(key.replace('novel_',''),fontsize=9)
    fig.suptitle('Exact alpha*T contribution; room-equal means');fig.tight_layout();fig.savefig(out/'UTILIZATION.png',dpi=160);plt.close(fig)
    # Preselect representative cases by GT properties only, independent of gains.
    cases=read(RUN/'configuration.json')['cases'];ranked=[]
    from stagea_gain.metrics import region_features
    for case in cases:
        folder=RUN/'gpu'/f"cohort{case['index']:04d}";gt=np.load(folder/'GT.npz');texture,edge=region_features(gt['rgb'][2].transpose(1,2,0),gt['depth_m'][2]);ranked.append((float(edge.mean()),float(texture.mean()),case))
    selected=[min(ranked,key=lambda x:x[0]),max(ranked,key=lambda x:x[0]),max(ranked,key=lambda x:x[1])]
    fig,axes=plt.subplots(3,7,figsize=(22,10))
    for row,(_,_,case) in enumerate(selected):
        folder=RUN/'gpu'/f"cohort{case['index']:04d}";gt=np.load(folder/'GT.npz');truth=gt['rgb'][2].transpose(1,2,0);axes[row,0].imshow(truth);axes[row,0].set_title(case['record']['name'],fontsize=8)
        for ai,arm in enumerate(SPECS):
            p=np.load(folder/(arm+'_RENDERS.npz'));rgb=p['rgb'][2].transpose(1,2,0);axes[row,1+ai].imshow(rgb);axes[row,1+ai].set_title(arm+' RGB');axes[row,4+ai].imshow(np.mean((rgb-truth)**2,axis=-1),vmin=0,vmax=.05,cmap='magma');axes[row,4+ai].set_title(arm+' squared error')
    for ax in axes.flat:ax.axis('off')
    fig.tight_layout();fig.savefig(out/'GT_SELECTED_EXAMPLES.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(14,10))
    for row,(_,_,case) in enumerate(selected):
        folder=RUN/'gpu'/f"cohort{case['index']:04d}";gt=np.load(folder/'GT.npz');depth=gt['depth_m'][2];vmax=float(np.quantile(depth[depth>0],.99))
        axes[row,0].imshow(depth,vmin=0,vmax=vmax,cmap='viridis');axes[row,0].set_title('GT observed depth (m)')
        for ai,arm in enumerate(SPECS):
            prediction=np.load(folder/(arm+'_RENDERS.npz'))['depth_m'][2];error=np.where(depth>0,abs(prediction-depth),np.nan);axes[row,1+ai].imshow(error,vmin=0,vmax=.5,cmap='magma');axes[row,1+ai].set_title(arm+' raw depth absolute error (m)')
    for ax in axes.flat:ax.axis('off')
    fig.tight_layout();fig.savefig(out/'GT_SELECTED_DEPTH_EXAMPLES.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5));bins=np.linspace(0,1,101)
    for arm in SPECS:
        per={}
        for case in cases:
            folder=RUN/'gpu'/f"cohort{case['index']:04d}";distance=np.load(folder/(arm+'_GEOMETRY_AUX.npz'))['gs_surface_distance_m'];weights=np.load(folder/(arm+'_PER_VIEW_GS_MASS.npy'))[2:].sum(0);room=case['record']['scene'].split('_')[0]
            curves=np.stack([np.searchsorted(np.sort(distance),bins,side='right')/len(distance),np.array([weights[distance<=b].sum()/weights.sum() if weights.sum()>0 else np.nan for b in bins])]);per.setdefault(room,[]).append(curves)
        curves=np.nanmean([np.nanmean(v,axis=0) for v in per.values()],axis=0)
        for ax,c in zip(axes,curves):ax.plot(bins,c,label=arm)
    for ax,title in zip(axes,['All GS equally weighted','Exact Novel contribution weighted']):ax.set(xlabel='GS distance to observed GT surface (m)',ylabel='Cumulative mass',title=title);ax.legend();ax.set_ylim(0,1)
    fig.tight_layout();fig.savefig(out/'GS_SURFACE_DISTANCE_CDF.png',dpi=160);plt.close(fig)
    write(out/'COMPLETE.json',dict(status='ALL_SEVEN_AXES_ANALYZED',parameter_updates=0,scope_mechanism=read(RUN/'gpu/COMPLETE.json'),scope_regions=read(RUN/'regions_full/ANALYSIS_COMPLETE.json'),limitations=['GT visible surface, not full mesh','One checkpoint seed per budget','Token count and decoder shape jointly differ','Oracle Novel features are explanatory, not inference router inputs']))
if __name__=='__main__':main()
