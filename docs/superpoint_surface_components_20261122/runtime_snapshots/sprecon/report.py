"""Final paired room bootstrap and figures from actual saved reconstruction outputs."""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np


def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);a=p.parse_args();run=a.run
    cfg=json.loads((run/'B1/configuration.json').read_text());doc=Path(cfg['report_directory']);metrics=[];curves=[]
    for arm in ('B0','B1','B2'):
        assert json.loads((run/arm/'evaluation/COMPLETE.json').read_text())['status']=='PASSED'
        for file in sorted((run/arm/'evaluation').glob('metrics_rank*.json')):metrics+=json.loads(file.read_text())
        if arm!='B0':
            assert json.loads((run/arm/'train/TRAINING_COMPLETE.json').read_text())['full_updates']==4172
            for file in sorted((run/arm/'train').glob('updates_rank*.jsonl')):
                rank=file.stem[-2:]
                curves.extend(dict(arm=arm,rank=rank,**json.loads(line)) for line in file.read_text().splitlines())
    keys=('psnr','ssim','lpips','depth_mae_m','depth_rmse_m')
    per_room=[];comparison=[]
    for arm in ('B0','B1','B2'):
        group=[r for r in metrics if r['arm']==arm]
        for room in sorted({r['room'] for r in group}):
            for split in ('context','novel'):
                subset=[r for r in group if r['room']==room and r['split']==split]
                if subset:per_room.append(dict(arm=arm,room=room,split=split,views=len(subset),**{k:float(np.mean([r[k] for r in subset if r[k] is not None])) for k in keys}))
        novel=[r for r in group if r['split']=='novel'];context=[r for r in group if r['split']=='context']
        comparison.append(dict(arm=arm,windows=1860,training_epochs=4,**{k:float(np.mean([r[k] for r in novel if r[k] is not None])) for k in keys},context_psnr=float(np.mean([r['psnr'] for r in context]))))
    pairs={};rng=np.random.default_rng(20261121)
    for first,second in [('B1','B0'),('B2','B1'),('B2','B0')]:
        left={r['room']:r['psnr'] for r in per_room if r['arm']==first and r['split']=='novel'}
        right={r['room']:r['psnr'] for r in per_room if r['arm']==second and r['split']=='novel'}
        assert left.keys()==right.keys()
        diff=np.array([left[k]-right[k] for k in sorted(left)])
        boot=np.array([rng.choice(diff,len(diff),replace=True).mean() for _ in range(10000)])
        pairs[first+'-'+second]=dict(view_mean_delta=next(r['psnr'] for r in comparison if r['arm']==first)-next(r['psnr'] for r in comparison if r['arm']==second),room_mean_delta=float(diff.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),rooms=len(diff),fraction_positive=float((diff>0).mean()))
    write_csv(doc/'MODEL_COMPARISON.csv',comparison);write_csv(doc/'PER_ROOM_RESULTS.csv',per_room);write_csv(doc/'PER_VIEW_RESULTS.csv',metrics)
    # Nested schedule/branch metrics remain in source JSONL; flattened numeric curve table.
    write_csv(doc/'TRAINING_CURVES.csv',[{k:v for k,v in r.items() if isinstance(v,(str,int,float))} for r in curves])
    (doc/'PAIRED_CONFIDENCE_INTERVALS.json').write_text(json.dumps(pairs,indent=2))
    usage=[];timings=[]
    for arm in ('B0','B1','B2'):
        for f in (run/arm/'evaluation').glob('timing_rank*.json'):timings.extend(dict(arm=arm,**r) for r in json.loads(f.read_text()))
        for f in (run/arm/'evaluation').glob('usage_rank*.json'):usage.extend(dict(arm=arm,**r) for r in json.loads(f.read_text()))
    (doc/'SUPERPOINT_USAGE.json').write_text(json.dumps(usage));write_csv(doc/'RUNTIME_COST.csv',timings)
    b1=[r for r in usage if r['arm']=='B1'];b2=[r for r in usage if r['arm']=='B2']
    distribution=dict(superpoint_count_quantiles=np.quantile([r['superpoints'] for r in b1],[0,.25,.5,.75,1]).tolist(),
        point_count_quantiles=np.quantile([p for r in b1 for p in r['point_counts']],[0,.25,.5,.75,.95,1]).tolist(),
        over1024_frequency=float(np.mean([r['superpoints']>1024 for r in b1])),
        repeated_anchor_fraction=float(np.mean([r['repeated_anchor_fraction'] for r in b1])),
        fallback_fraction=float(np.mean([r['fallback_fraction'] for r in b2])),
        residual_bound_violations=sum(r['residual_bound_violations'] for r in b2),
        collapsed_child_fraction=float(np.mean([r['collapsed_child_fraction'] for r in b2])),
        residual_dominates_support_fraction=float(np.mean([r['residual_dominates_support_fraction'] for r in b2])))
    (doc/'SUPERPOINT_DISTRIBUTION.json').write_text(json.dumps(distribution,indent=2))
    figures(run,doc)
    training_plot(curves,doc)
    text=['# Superpoint-guided Spatial Tokens 实验结果','',
        'B0复用历史4Epoch；B1/B2从相同seed42原始构造训练4172updates，未加载B0 Decoder。冻结同一预适配VGGT。',
        '评测统一1860窗/312扫描；RGB float32，LPIPS-VGG，SSIM skimage，Depth为原始米制，不使用深度对齐。历史PNG/官方depth scale-shift结果仅作参考。',
        '房间为sceneXXXX前缀，房间bootstrap配对95%区间；单种子历史B0的硬件/随机轨迹限制仍存在。','',
        '|Model|Novel PSNR|SSIM|LPIPS|Depth MAE m|RMSE m|Context PSNR|','|---|---:|---:|---:|---:|---:|---:|']
    for r in comparison:text.append('|'+r['arm']+'|'+'|'.join(f'{r[k]:.6f}' for k in [*keys,'context_psnr'])+'|')
    text+=['','Q1：核心重建损失/优化器/数据顺序/冻结骨干/4Epoch预算匹配。B0历史decoder评测FP32；本轮全部FP32评测。新模块属于reconstruction独立梯度分支；理解监督与重建无图连接，见隔离收据。',
        'Q2：实际分布见SUPERPOINT_DISTRIBUTION.json；每区保底1，再sqrt(P)最大余数；容量不足时先重分配，多点总量不足才确定性重复。',
        'Q3：B1−B0房间配对结果：'+json.dumps(pairs['B1-B0']),
        'Q4：B2−B1房间配对结果：'+json.dumps(pairs['B2-B1']),
        'Q5：真实支持扰动与新分支梯度见smoke/SUPERPOINT*.json；全评测后备比例与残差上界违例：'+json.dumps(distribution),
        'Q6：本报告以Novel RGB指标为主；GT depth只用于评测。Context和Novel均单独列出，输入pointmap距离不是成功判据。']
    h1=pairs['B1-B0']['ci95'][0]>0;h2=pairs['B2-B1']['ci95'][0]>0
    decisions={(True,True):'情况A：初始化与局部支持生成均有配对PSNR收益，可继续研究自适应预算或共享tokens，但须独立种子复验。',
        (True,False):'情况B：初始化有证据支持；当前局部支持生成未证明额外必要性，不自动增加loss或复杂decoder。',
        (False,True):'情况C：收益证据主要来自局部支持生成，下一步应比较更简单的支持机制。',
        (False,False):'情况D：本轮未证实收益；核验实现与训练收据后停止此原型，不追加几何loss或训练阶段。'}
    base=next(r for r in comparison if r['arm']=='B0')
    for row in comparison[1:]:
        text.append(row['arm']+'相对B0的Novel变化：'+json.dumps({key:row[key]-base[key] for key in keys},ensure_ascii=False)+'；Context PSNR变化：'+str(row['context_psnr']-base['context_psnr']))
    text+=['Q7：'+decisions[(h1,h2)],
        '', '完整数值、真实图、训练曲线与checkpoint身份见同目录交付；收益判断须同时审视LPIPS、深度及运行成本。']
    (doc/'REPORT_ZH.md').write_text('\n\n'.join(text)+'\n')
    manifest=json.loads((doc/'MANIFEST.json').read_text());manifest.update(status='TRAINING_AND_EVALUATION_COMPLETE',paired_psnr=pairs)
    for arm in ('B1','B2'):
        path=run/arm/'train/checkpoint_final_live.pt';h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
        manifest[arm]=dict(checkpoint=str(path),sha256=h.hexdigest(),updates=4172)
    (doc/'MANIFEST.json').write_text(json.dumps(manifest,indent=2));(run/'COMPLETE.json').write_text(json.dumps(dict(status='PASSED',report=str(doc))))


def training_plot(curves,doc):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for arm in ('B1','B2'):
        values=[r for r in curves if r['arm']==arm]
        steps=sorted({r['update'] for r in values})
        # Match updates across all eight ranks; no smoothing changes the raw CSV.
        grouped={step:[] for step in steps}
        for row in values:grouped[row['update']].append(row)
        for ax,key in zip(axes,('loss_recon','psnr_novel')):
            ax.plot(steps,[np.mean([r[key] for r in grouped[step]]) for step in steps],label=arm,linewidth=.6)
            ax.set_xlabel('optimizer update');ax.set_ylabel(key);ax.legend()
    fig.tight_layout();fig.savefig(doc/'FIGURES/training_curves.png');plt.close(fig)


def figures(run,doc):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import torch
    folder=doc/'FIGURES';folder.mkdir(exist_ok=True)
    for file in sorted((run/'B0/evaluation/predictions').glob('*.npz')):
        data={arm:np.load(run/arm/'evaluation/predictions'/file.name) for arm in ('B0','B1','B2')}
        view=2;fig,axes=plt.subplots(3,4,figsize=(16,11))
        axes[0,0].imshow(data['B0']['gt'][view].transpose(1,2,0));axes[0,0].set_title('GT RGB')
        axes[1,0].axis('off');axes[2,0].imshow(data['B0']['gt_depth'][view],vmin=0,vmax=5);axes[2,0].set_title('GT depth m')
        for col,arm in enumerate(('B0','B1','B2'),1):
            d=data[arm];axes[0,col].imshow(d['rgb'][view].transpose(1,2,0));axes[0,col].set_title(arm)
            axes[1,col].imshow(np.abs(d['rgb'][view]-d['gt'][view]).mean(0),vmin=0,vmax=.3,cmap='magma');axes[1,col].set_title('RGB absolute error')
            axes[2,col].imshow(d['depth'][view],vmin=0,vmax=5);axes[2,col].set_title('Novel depth m')
        for ax in axes.flat:ax.axis('off')
        fig.tight_layout();fig.savefig(folder/(file.stem+'_reconstruction.png'));plt.close(fig)
        t=torch.load(run/'B2/evaluation/predictions'/(file.stem+'_tokens.pt'),map_location='cpu',weights_only=False)
        fig=plt.figure(figsize=(16,5));ax=fig.add_subplot(131,projection='3d');points=t['points'].numpy();labels=t['labels'].numpy()
        ax.scatter(*points.T,c=labels,s=2,cmap='tab20');ax.scatter(*t['anchors'][0].numpy().T,c='black',s=1,alpha=.4);ax.set_title('Context pointmap / superpoint partition')
        ax=fig.add_subplot(132);ax.bar(np.arange(len(t['plan']['allocation'])),t['plan']['allocation'].numpy());ax.set_title('Token allocation (sum=1024)')
        ax=fig.add_subplot(133,projection='3d');state=t['state'];eligible=torch.where(~state['fallback'][0])[0]
        token=int(eligible[len(eligible)//2]) if len(eligible) else 0
        owner=t['owner'][0,token];region=points[labels==int(owner)]
        if len(region):ax.scatter(*(region.T),s=2,alpha=.2,label='superpoint')
        support=state['support'][0,token].numpy()/4;child=state['centers'][0,token].numpy()/4
        ax.scatter(*support[state['mask'][0,token].numpy()].T,s=22,label='support')
        scale=t['gaussians'][0,token*64:(token+1)*64,4:7].mean(-1).numpy()
        ax.scatter(*child.T,s=np.clip(30*scale/max(float(scale.mean()),1e-9),2,150),label='child centers (size: GS scale)')
        ax.scatter(*t['anchors'][0,token].numpy(),s=60,marker='x',label='anchor');ax.legend();ax.set_title(f'Real token {token}')
        fig.tight_layout();fig.savefig(folder/(file.stem+'_allocation_support.png'));plt.close(fig)

if __name__=='__main__':main()
