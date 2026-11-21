"""Only plot real saved predictions; method diagram is explicitly schematic."""
from pathlib import Path
import json
import numpy as np
from gcad.experiment import write,csvwrite


def architecture(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,4));ax.axis('off')
    texts=['Context RGB + K\nFrozen VGGT / FPS','Anchor center + radius\nSpatial token feature',
           'Live geometry decoder\n64 raw child offsets','B2: R, s per token\nBounded local support',
           'Child GS centers\nOriginal scale / quaternion','Live appearance decoder\nSH1 / opacity -> rendering']
    for i,t in enumerate(texts):
        x=.08+i*.168
        ax.text(x,.6,t,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round',fc='#e6eff8'))
        if i<5:ax.annotate('',xy=(x+.10,.6),xytext=(x+.065,.6),arrowprops=dict(arrowstyle='->'))
    ax.text(.5,.16,'B0: a + r d     |     B1: a + r (d + residual)     |     B2: a + r R [s * C clip(R^T d / C)]',ha='center')
    ax.set_title('Method schematic (not experimental evidence)');fig.savefig(path,bbox_inches='tight',dpi=160);plt.close(fig)


def summarize(run,cfg,rows,curves,efficiency):
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics=['psnr','ssim','lpips','depth_mae_m','depth_rmse_m'];rooms=[];comparison=[]
    last=[r for r in rows if r['step']==cfg['steps']]
    for arm in ('B0','B1','B2'):
        for room in sorted({r['room'] for r in last}):
            for split in ('context','novel'):
                rr=[r for r in last if r['arm']==arm and r['room']==room and r['split']==split]
                rooms.append(dict(arm=arm,room=room,split=split,**{m:float(np.mean([r[m] for r in rr if r[m] is not None])) for m in metrics}))
        novel=[r for r in rooms if r['arm']==arm and r['split']=='novel']
        context=[r for r in rooms if r['arm']==arm and r['split']=='context']
        comparison.append(dict(arm=arm,**{m:float(np.mean([r[m] for r in novel])) for m in metrics},context_psnr=float(np.mean([r['psnr'] for r in context]))))
    csvwrite(run/'PER_ROOM_RESULTS.csv',rooms);csvwrite(run/'MODEL_COMPARISON.csv',comparison)
    delta={};rng=np.random.default_rng(cfg['seed'])
    for control in ('B0','B1'):
        d={}
        for m in metrics:
            vals=[]
            for room in sorted({r['room'] for r in rooms}):
                a=next(r for r in rooms if r['arm']=='B2' and r['room']==room and r['split']=='novel')
                b=next(r for r in rooms if r['arm']==control and r['room']==room and r['split']=='novel')
                vals.append(a[m]-b[m])
            v=np.array(vals);boot=v[rng.integers(0,len(v),(2000,len(v)))].mean(1)
            d[m]=dict(mean=float(v.mean()),room_CI95=np.quantile(boot,[.025,.975]).tolist(),positive_rooms=int((v>0).sum()))
        delta[control]=d
    signal=all(delta[c]['psnr']['mean']>=.3 and delta[c]['psnr']['room_CI95'][0]>0 and delta[c]['lpips']['mean']<0 for c in ('B0','B1'))
    write(run/'DECISION.json',dict(followup_signal=signal,paired_deltas=delta,
        recommendation='先补配对种子及未参与选择的房间，不直接完整从零训练' if signal else '停止追加此原型的大规模训练；不否定整个研究方向',automatic_stage_C=False))
    fig,axes=plt.subplots(1,3,figsize=(13,3.5))
    for arm in ('B0','B1','B2'):
        cc=[c for c in curves if c['arm']==arm];axes[0].plot([c['step'] for c in cc],[c['loss'] for c in cc],label=arm,alpha=.75)
        steps=sorted({r['step'] for r in rows})
        for axis,m in zip(axes[1:],('psnr','lpips')):
            axis.plot(steps,[np.mean([r[m] for r in rows if r['arm']==arm and r['step']==s and r['split']=='novel']) for s in steps],label=arm)
    for ax,title in zip(axes,('Training RGB loss','Validation Novel PSNR','Validation Novel LPIPS')):
        ax.set(title=title,xlabel='Training step');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(run/'FIGURES/Figure4_curves.png',dpi=160);plt.close(fig)
    structure=[]
    for i,rec in enumerate(cfg['evaluation'][:3]):
        name=rec['name'];preds={a:np.load(run/'predictions'/a/f'{name}.npz') for a in ('B0','B1','B2')}
        v=2;gt=preds['B0']['gt'][v];fig,axes=plt.subplots(3,4,figsize=(13,9))
        axes[0,0].imshow(gt.transpose(1,2,0));axes[0,0].set_title('GT Novel RGB')
        axes[1,0].axis('off');axes[2,0].imshow(preds['B0']['gt_depth'][v],vmin=0,vmax=10);axes[2,0].set_title('GT depth m, fixed [0,10]')
        for col,arm in enumerate(('B0','B1','B2'),1):
            p=preds[arm];axes[0,col].imshow(p['rgb'][v].transpose(1,2,0));axes[0,col].set_title(arm)
            axes[1,col].imshow(np.abs(p['rgb'][v]-gt).mean(0),vmin=0,vmax=.3,cmap='magma');axes[1,col].set_title('RGB error, fixed [0,.3]')
            axes[2,col].imshow(p['depth'][v],vmin=0,vmax=10);axes[2,col].set_title('Depth m, fixed [0,10]')
        for ax in axes.flat:ax.axis('off')
        fig.tight_layout();fig.savefig(run/f'FIGURES/Figure3_{i}.png',dpi=140);plt.close(fig)
        data={a:torch.load(run/'predictions'/a/f'{name}_tokens.pt',weights_only=False) for a in ('B0','B1','B2')}
        s=data['B2']['state']['scales'][0];ratio=s.max(-1).values/s.min(-1).values
        ids=[int(ratio.argmax()),int(ratio.argsort()[len(ratio)//2]),int(ratio.argmin())]
        fig=plt.figure(figsize=(12,4))
        for col,tid in enumerate(ids):
            ax=fig.add_subplot(1,3,col+1,projection='3d');anchor=data['B2']['anchors'][0,tid].detach().numpy()
            for arm in ('B0','B1','B2'):
                pts=data[arm]['gs'][0,tid*64:(tid+1)*64,:3].detach().numpy()-anchor
                ax.scatter(*pts.T,s=5,label=arm,alpha=.6)
            r=data['B2']['state']['rotation'][0,tid].detach().numpy();scale=s[tid].detach().numpy()
            radius=float(data['B2']['radius'][0,tid]);bound=float(json.loads((run/'CACHE_COMPLETE.json').read_text())['bound'])
            ax.scatter(0,0,0,c='black',marker='x')
            for k in range(3):
                vec=r[:,k]*scale[k]*radius*bound
                ax.plot([0,vec[0]],[0,vec[1]],[0,vec[2]],color='black',alpha=.5)
            # GS shape axes come from actual child quaternion and scale, not token support.
            gs=data['B2']['gs'][0,tid*64:(tid+1)*64]
            for child in range(0,64,16):
                q=gs[child,7:11].detach().numpy();w,x,y,z=q
                rot=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                              [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                              [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
                center=gs[child,:3].detach().numpy()-anchor
                for k in range(3):
                    axis=rot[:,k]*float(gs[child,4+k]);ends=np.stack((center-axis,center+axis));ax.plot(*ends.T,c='orange',alpha=.6)
            ax.set_title(f'Token {tid}, anisotropy={ratio[tid]:.2f}');ax.legend(fontsize=7)
        fig.suptitle('Real outputs: high / median / low anisotropy; no semantic claim; native units')
        fig.tight_layout();fig.savefig(run/f'FIGURES/Figure2_{i}.png',dpi=150);plt.close(fig)
        state=data['B2']['state'];raw=state['raw'];centers=state['centers']
        structure.append(dict(window=name,anisotropy_mean=float(ratio.mean()),anisotropy_p95=float(torch.quantile(ratio,.95)),
            scale_identity_rms=float((s-1).square().mean().sqrt()),clip_fraction=float(state['clip_fraction']),
            raw_vs_structured_rms=float((raw-centers).square().mean().sqrt()),disabled=data['B2']['disabled'],
            rotation_det_min=float(torch.linalg.det(state['rotation']).min())))
    write(run/'STRUCTURE_USAGE.json',structure)
    text=['# Structure-aware Token 真实结果','',f"每组 {cfg['steps']} steps，seed {cfg['seed']}；16训练房间，8独立验证房间；65536 GS，SH1。",
          '', '|模型|Novel PSNR|SSIM|LPIPS|Depth MAE m|Depth RMSE m|Context PSNR|','|---|---:|---:|---:|---:|---:|---:|']
    for r in comparison:text.append('|'+r['arm']+'|'+'|'.join(f'{r[m]:.5f}' for m in metrics+['context_psnr'])+'|')
    text += ['', 'Q1：中心与第6近邻半径由预测点云FPS初始化；学习Token加位置/RGB内容和采样视觉特征；原位置 a+r*d，无界raw Child XYZ，GS自有scale/quaternion。',
       'Q2：B2的共享R/s控制有限局部盒支持，B1同参数自由残差；支持内部仍存在重参数化自由。剪裁很少时约束可能较弱，不能声称已经消除补偿。',
       'Q3：上表为真实Novel结果；B2−B0/B1配对房间差值及bootstrap区间见DECISION.json。',
       'Q4：STRUCTURE_USAGE.json记录分布，Figure2只展示预设前三窗口高/中/低各向异性Token，未确认平面/细杆语义，不能据此证明普遍几何可解释性。',
       'Q5：STRUCTURE_USAGE.json含关闭结构的中心/RGB差值、裁剪占比；有限支持以外不能自由抵消，但支持内部补偿不可辨识，缺少收益时不将尺度差异视作结构学习证据。',
       'Q6：'+('存在补种子验证信号；暂不启动完整从零训练。' if signal else '当前未达到继续门槛，不启动完整从零训练。'),
       'Q7：仅增加各向异性Anchor支持不足以构成论文新颖性；本轮只是Token共享局部支持参与Child中心生成的原型。尚未完成AnchorSplat/Anchor3DGS原文逐项比对，不作优先权或充分新颖性结论。',
       '', '单种子验证集用于方法选择，不是未参与选择的最终测试。推理耗时为冻结前端缓存后完整几何+外观Decoder，不包含VGGT和FPS；前端单次冷耗时见CACHE_COMPLETE。Stage A真实单batch更新已在Stage B前恢复参数/优化器和RNG。']
    (run/'REPORT_ZH.md').write_text('\n'.join(text)+'\n')
