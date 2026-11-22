"""Deterministic scientific figures; no generated imagery or cherry-picking."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gcad.appearance import project
from gcad.data import read_context


def architecture(path):
    fig,ax=plt.subplots(figsize=(12,5));ax.set_xlim(0,12);ax.set_ylim(0,5);ax.axis('off')
    boxes=[(1.5,4,'Context RGB + known K'),(5,4,'VGGT / FPS / Geometry decoder\nFROZEN: 1024 x 64 GS'),
           (9.5,4,'Final child XYZ / scale / rotation\nunchanged'),(2.5,2,'Original RGB / Plucker patch memory'),
           (6.5,2,'Original geometry-token query\n+ original 6-layer appearance attention'),
           (10,2,'Child-projected sampling\nB1: parent; B2: child center'),(7.5,.5,'Child residual + original SH1 / opacity Head')]
    for x,y,s in boxes:ax.text(x,y,s,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round',fc='#e6f1f7',ec='#326884'))
    for a,b in [((3,4),(3.7,4)),((6.5,4),(8,4)),((5,3.6),(6.5,2.5)),((9.5,3.6),(10,2.5)),((4.2,2),(5,2)),((3,1.6),(9.2,1.6)),((6.5,1.5),(7.5,.9)),((10,1.5),(8.5,.7))]:
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#326884'))
    fig.savefig(path,dpi=180,bbox_inches='tight');plt.close(fig)


def figures(run,cfg,windows,curves):
    out=run/'FIGURES';out.mkdir(exist_ok=True);architecture(out/'Figure1_architecture.png')
    fig,ax=plt.subplots(figsize=(8,4))
    for arm in ('B0','B1','B2'):
        rows=[r for r in curves if r['arm']==arm];vals=np.array([r['loss'] for r in rows]);smooth=np.convolve(vals,np.ones(10)/10,'valid')
        ax.plot(np.arange(10,len(vals)+1),smooth,label=arm)
    ax.set(xlabel='Update',ylabel='RGB loss (10-step moving mean)');ax.legend();fig.savefig(out/'training_curves.png',dpi=180,bbox_inches='tight');plt.close(fig)
    independent=[r for r in cfg['evaluation'] if r['cohort']=='independent8']
    def score(rec):
        def val(arm):return next(r['psnr'] for r in windows if r['arm']==arm and r['window']==rec['name'] and r['split']=='novel')
        return val('B2')-val('B0')
    # Best, nearest-to-zero, worst; labels remain truthful if all have one sign.
    choices=[('largest gain',max(independent,key=score)),('closest to zero',min(independent,key=lambda r:abs(score(r)))),('largest loss',min(independent,key=score))]
    fig,axes=plt.subplots(3,7,figsize=(19,9))
    for row,(label,rec) in enumerate(choices):
        arrays={a:np.load(run/'predictions'/a/f'{rec["name"]}.npz') for a in ('B0','B1','B2')};v=2;gt=arrays['B0']['gt'][v].transpose(1,2,0)
        panels=[gt]+[arrays[a]['rgb'][v].transpose(1,2,0) for a in ('B0','B1','B2')]
        for col,im in enumerate(panels):axes[row,col].imshow(im,vmin=0,vmax=1)
        for col,a in enumerate(('B0','B1','B2'),4):axes[row,col].imshow(np.abs(panels[col-3]-gt).mean(-1),vmin=0,vmax=.3,cmap='magma')
        axes[row,0].set_ylabel(f'{label}\n{rec["scene"]}\ndPSNR {score(rec):+.3f} dB')
        for col in range(7):axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
    for ax,label in zip(axes[0],['GT','B0','B1 parent','B2 child','B0 error [0,.3]','B1 error [0,.3]','B2 error [0,.3]']):ax.set_title(label)
    fig.tight_layout();fig.savefig(out/'Figure2_4_RGB_success_neutral_failure.png',dpi=160);plt.close(fig)
    # Choose fixed window/parent/child without consulting image quality.
    rec=independent[0];ctx=torch.load(run/'cache'/f'{rec["name"]}.pt',map_location='cpu',weights_only=True)
    inp=read_context(cfg['data_root'],rec);parent=0;child=0
    child_g,child_ok=project(ctx['partial'][...,:3],ctx['cameras'],ctx['intrinsics'],(256,256))
    parent_g,parent_ok=project(ctx['anchors'],ctx['cameras'],ctx['intrinsics'],(256,256))
    both=(child_ok[0].all(0)&parent_ok[0].all(0).repeat_interleave(64))
    if both.any():
        # First valid child of a parent with two valid projections.
        child=int(both.nonzero()[0]);parent=child//64
    fig,axes=plt.subplots(2,2,figsize=(10,9))
    feature=ctx['rgb_tokens'].reshape(1,2,16,16,2048).float().norm(dim=-1)[0]
    for v in range(2):
        axes[0,v].imshow(inp['rgb'][0,v].permute(1,2,0))
        axes[1,v].imshow(feature[v],extent=(-.5,255.5,255.5,-.5),cmap='viridis')
    for row in range(2):
      for v,ax in enumerate(axes[row]):
        for grid,ok,index,color,label in [(parent_g,parent_ok,parent,'cyan','parent'),(child_g,child_ok,child,'red','child')]:
            if ok[0,v,index]:
                x,y=((grid[0,v,index]+1)*128).tolist();ax.scatter(x-.5,y-.5,c=color,s=45,label=label)
        ax.set_title(f'Context {v}: parent {parent}, child {child%64}' + (' / memory feature norm' if row else ' / RGB'));ax.legend()
    fig.savefig(out/'Figure3_parent_child_projection.png',dpi=180,bbox_inches='tight');plt.close(fig)
    # Explicit invalidity example, distinguished from unmeasured occlusion.
    rate=(~child_ok[0]).float().mean(0)
    idx=int(rate.argmax());write=dict(window=rec['name'],found_invalid=bool(rate[idx]>0),child_index=idx,valid_per_view=child_ok[0,:,idx].tolist(),
        projected_center=ctx['partial'][0,idx,:3].tolist(),occlusion_measured=False,
        note='Frustum/padding validity is implemented; occlusion is not estimated. Largest loss can still be positive if every window improves.')
    (out/'Figure4_invalid_projection_case.json').write_text(json.dumps(write,indent=2)+'\n')
