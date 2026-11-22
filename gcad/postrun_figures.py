"""Review figures from actual per-view results, without rerunning any model."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    root=Path(__file__).resolve().parents[1];run=root/'experiments/gcad_fresh4_frozen_20261121_v1';out=root/'docs/gaussian_conditioned_appearance_20261121/FIGURES'
    rows=list(csv.DictReader(open(run/'PER_VIEW_RESULTS.csv')));idx={(r['arm'],r['window'],r['view']):r for r in rows}
    cases=[]
    for r in rows:
        if r['arm']=='B2' and r['cohort']=='independent8' and r['split']=='novel':
            delta=float(r['psnr'])-float(idx['B0',r['window'],r['view']]['psnr']);cases.append((delta,r['window'],int(r['view'])))
    selected=[('Best novel view',max(cases)),('Closest to zero',min(cases,key=lambda x:abs(x[0]))),('Worst novel view',min(cases))]
    fig,axes=plt.subplots(3,7,figsize=(18,9));records=[]
    for row,(label,(delta,window,view)) in enumerate(selected):
        arrays={a:np.load(run/'predictions'/a/f'{window}.npz') for a in ('B0','B1','B2')};gt=arrays['B0']['gt'][view].transpose(1,2,0)
        for col,img in enumerate([gt]+[arrays[a]['rgb'][view].transpose(1,2,0) for a in ('B0','B1','B2')]):axes[row,col].imshow(img,vmin=0,vmax=1)
        for col,arm in enumerate(('B0','B1','B2'),4):
            error=np.abs(arrays[arm]['rgb'][view]-arrays['B0']['gt'][view]).mean(0);axes[row,col].imshow(error,vmin=0,vmax=.3,cmap='magma')
        axes[row,0].set_ylabel(f'{label}\n{window}\nview {view}: {delta:+.5f} dB',fontsize=8)
        for ax in axes[row]:ax.set_xticks([]);ax.set_yticks([])
        records.append(dict(label=label,window=window,view=view,delta_psnr_B2_B0=delta))
    for ax,name in zip(axes[0],['GT','B0','B1','B2','B0 error [0,.3]','B1 error [0,.3]','B2 error [0,.3]']):ax.set_title(name)
    fig.tight_layout();fig.savefig(out/'Figure4_actual_per_view_success_neutral_failure.png',dpi=160);plt.close(fig)
    (out/'Figure4_actual_per_view_cases.json').write_text(json.dumps(dict(cases=records,independent_novel_views=len(cases),negative_views=sum(r[0]<0 for r in cases)),indent=2)+'\n')
if __name__=='__main__':main()
