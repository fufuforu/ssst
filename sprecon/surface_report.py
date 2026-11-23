"""Report B3 official held-out scores; compare existing completed arms only."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from siu3r_protocol import baseline,frame_rows,KEYS,read,write,csvwrite


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);a=p.parse_args();run=a.run.resolve()
    cfg=read(run/'B3/configuration.json');doc=Path(cfg['report_directory']);fig=doc/'FIGURES';fig.mkdir(exist_ok=True)
    b3=read(run/'B3/siu3r/RESULTS.json');assert b3['status']=='PASSED'
    results=[baseline()]
    parent=Path(cfg['parent_B2_config']).parents[1]
    for arm in ('B1','B2'):
        file=parent/arm/'siu3r/RESULTS.json'
        if file.is_file():results.append(read(file))
    results.append(b3)
    comparison=[dict(arm=r['arm'],**{k:r['novel'][k] for k in KEYS},context_psnr=r['context']['psnr']) for r in results]
    csvwrite(doc/'MODEL_COMPARISON.csv',comparison)
    frames=[]
    for result in results:frames+=frame_rows(run if result['arm'] in ('B0','B3') else parent,result['arm'])
    csvwrite(doc/'PER_VIEW_RESULTS.csv',frames)
    rooms=[]
    for arm in [r['arm'] for r in results]:
        for room in sorted({r['room'] for r in frames}):
            for split in ('novel','context'):
                rows=[r for r in frames if r['arm']==arm and r['room']==room and r['split']==split]
                if rows:rooms.append(dict(arm=arm,room=room,split=split,**{k:float(np.mean([r[k] for r in rows])) for k in KEYS}))
    csvwrite(doc/'PER_ROOM_RESULTS.csv',rooms)
    rng=np.random.default_rng(20261122);paired={}
    novel={r['room']:r['psnr'] for r in rooms if r['arm']=='B3' and r['split']=='novel'}
    for result in results[:-1]:
        other={r['room']:r['psnr'] for r in rooms if r['arm']==result['arm'] and r['split']=='novel'}
        assert novel.keys()==other.keys()
        delta=np.array([novel[k]-other[k] for k in sorted(novel)])
        bootstrap=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(10000)])
        paired['B3-'+result['arm']]=dict(mean_room_delta=float(delta.mean()),ci95=np.quantile(bootstrap,[.025,.975]).tolist(),rooms=len(delta))
    write(doc/'PAIRED_CONFIDENCE_INTERVALS.json',paired)
    updates=[json.loads(line) for line in (run/'B3/train/updates_rank00.jsonl').read_text().splitlines()]
    assert len(updates)==4172
    fields=['update','loss_recon','psnr_context','psnr_novel','seconds','peak_allocated_bytes']+[k for k in updates[0] if k.startswith(('surface_','support_'))]
    csvwrite(doc/'TRAINING_CURVES.csv',[{k:r[k] for k in fields} for r in updates])
    usage={k:dict(mean=float(np.mean([r[k] for r in updates])),max=float(max(r[k] for r in updates))) for k in fields if k.startswith(('surface_','support_'))}
    assert usage['surface_cross_component_weight']['max']==0
    write(doc/'STRUCTURE_USAGE.json',dict(rank=0,updates=4172,metrics=usage,scope='training rank0 observations; not a held-out accuracy metric'))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    # Actual final checkpoint official PNGs: no synthetic reconstruction images.
    root=run/'B3/siu3r/novel'
    for n,folder in enumerate(sorted(d for d in root.iterdir() if d.is_dir())[:6]):
        name=sorted((folder/'rgb').glob('*.png'))[0].name
        gt=np.array(Image.open(folder/'rgb_gt'/name).convert('RGB'))/255
        images=[('GT',gt)]
        for result in results:
            arm=result['arm']
            image=(folder/'rgb'/name) if arm=='B3' else (parent/arm/'siu3r/novel'/folder.name/'rgb'/name) if arm!='B0' else None
            if image is not None and image.is_file():images.append((arm,np.array(Image.open(image).convert('RGB'))/255))
        f,axes=plt.subplots(2,len(images),figsize=(4*len(images),7),squeeze=False)
        for j,(label,img) in enumerate(images):
            axes[0,j].imshow(img);axes[0,j].set_title(label);axes[1,j].imshow(np.abs(img-gt).mean(-1),vmin=0,vmax=.3,cmap='inferno')
            axes[0,j].axis('off');axes[1,j].axis('off')
        f.suptitle(folder.name+' / '+name+' / official final checkpoint PNG');f.tight_layout();f.savefig(fig/f'novel_{n}.png');plt.close(f)
    # Final model local supports captured by exporter before any GT rendering.
    import torch
    for n,file in enumerate(sorted((run/'B3/siu3r/evaluation').glob('SURFACE_FINAL_*.pt'))):
        state=torch.load(file,map_location='cpu',weights_only=False)
        order=torch.argsort(state['component_count'][0],descending=True)[:4]
        f=plt.figure(figsize=(16,4))
        for j,index in enumerate(order):
            idx=int(index);ax=f.add_subplot(1,4,j+1,projection='3d');mask=state['mask'][0,idx]
            pts=state['support'][0,idx,mask].numpy();labels=state['labels'][0,idx,mask].numpy()
            centers=state['centers'][0,idx].numpy();owner=state['owner'][0,idx].numpy()
            ax.scatter(*pts.T,c=labels,cmap='tab20',s=40,marker='x');ax.scatter(*centers.T,c=owner,cmap='tab20',s=8,alpha=.5);ax.set_title(f'Token {idx}, {int(state["component_count"][0,idx])} components')
        f.suptitle('Final B3: observed supports (x) and 64 generated child centers (dots)');f.tight_layout();f.savefig(fig/f'support_{n}.png');plt.close(f)
    lines=['# B3：表面连通分量与 Child 归属实验','B3 从头完成4Epoch/4172更新，固定1024Token、每Token64GS、SH1、原损失与冻结VGGT。主评测沿用B0的SIU3R官方协议；B0使用已有Epoch4历史结果。',
        '|Model|Novel PSNR|SSIM|LPIPS|AbsRel|RMSE|Context PSNR|','|---|---:|---:|---:|---:|---:|---:|']
    for row in comparison:lines.append('|'+row['arm']+'|'+'|'.join(f'{row[k]:.6f}' for k in (*KEYS,'context_psnr'))+'|')
    lines+=['逐房间配对PSNR置信区间：'+json.dumps(paired,ensure_ascii=False),
        '本版本验证距离邻接分组、固定Child归属和间距控制残差，不代表已经学会平面/曲面/细长结构分类。未完成的B1/B2不纳入比较；单种子结果有随机性限制。',
        'STRUCTURE_USAGE.json来自训练rank0；正式Novel-view RGB指标独立于输入点图贴合度。真实最终checkpoint图见FIGURES，局部支持捕获发生于GT渲染前。']
    (doc/'REPORT_ZH.md').write_text('\n\n'.join(lines)+'\n')
    manifest=read(doc/'MANIFEST.json');manifest.update(status='TRAINING_AND_SIU3R_COMPLETE',results=comparison,paired=paired,checkpoint=str(run/'B3/train/checkpoint_final_live.pt'));write(doc/'MANIFEST.json',manifest)
    write(run/'COMPLETE.json',dict(status='PASSED',report=str(doc/'REPORT_ZH.md')))

if __name__=='__main__':main()
