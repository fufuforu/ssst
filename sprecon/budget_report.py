"""Official SIU3R B1 budget-variant report from existing per-view scores."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from sprecon.siu3r_protocol import read,write,csvwrite,frame_rows,KEYS


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);a=p.parse_args();run=a.run.resolve()
    cfg=read(run/'B1/configuration.json');doc=Path(cfg['report_directory']);result=read(run/'B1/siu3r/RESULTS.json');assert read(run/'B1/siu3r/FORMAL_COMPLETE.json')['status']=='PASSED'
    assert result['windows']==1860 and result['training_epochs']==4
    with (Path(cfg['reference_report'])/'MODEL_COMPARISON.csv').open() as f:reference=list(csv.DictReader(f))
    old=[{k:r[k] for k in ['arm',*KEYS,'context_psnr']} for r in reference]
    new=dict(arm='B1_4096x8',**{k:result['novel'][k] for k in KEYS},context_psnr=result['context']['psnr']);comparison=old+[new]
    csvwrite(doc/'MODEL_COMPARISON.csv',comparison)
    frames=frame_rows(run,'B1')
    for r in frames:r['arm']='B1_4096x8'
    csvwrite(doc/'PER_VIEW_RESULTS.csv',frames);rooms=[]
    for room in sorted({r['room'] for r in frames}):
        for split in ('context','novel'):
            rows=[r for r in frames if r['room']==room and r['split']==split]
            rooms.append(dict(arm='B1_4096x8',room=room,split=split,**{k:float(np.mean([r[k] for r in rows])) for k in KEYS}))
    csvwrite(doc/'PER_ROOM_RESULTS.csv',rooms)
    with (Path(cfg['reference_report'])/'PER_ROOM_RESULTS.csv').open() as f:prior=list(csv.DictReader(f))
    current={r['room']:r['psnr'] for r in rooms if r['split']=='novel'};paired={};rng=np.random.default_rng(20261123)
    for arm in ('B0','B1','B2','B3'):
        other={r['room']:float(r['psnr']) for r in prior if r['arm']==arm and r['split']=='novel'};assert current.keys()==other.keys()
        d=np.array([current[k]-other[k] for k in sorted(current)]);b=np.array([rng.choice(d,len(d),replace=True).mean() for _ in range(10000)])
        paired['B1_4096x8-'+arm]=dict(mean_room_delta=float(d.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),rooms=len(d),mean_view_delta=float(new['psnr'])-float(next(r for r in old if r['arm']==arm)['psnr']))
    write(doc/'PAIRED_CONFIDENCE_INTERVALS.json',paired)
    updates=[json.loads(x) for x in (run/'B1/train/updates_rank00.jsonl').read_text().splitlines()];assert len(updates)==4172
    fields=['update','loss_recon','psnr_context','psnr_novel','seconds','peak_allocated_bytes','superpoint_count','repeated_anchor_fraction']
    csvwrite(doc/'TRAINING_CURVES.csv',[{k:r[k] for k in fields} for r in updates])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    fig=doc/'FIGURES';fig.mkdir(exist_ok=True)
    reference_images=Path(cfg['reference_B1_run'])/'siu3r/novel'
    for n,folder in enumerate(sorted(p for p in (run/'B1/siu3r/novel').iterdir() if p.is_dir())[:6]):
        name=sorted((folder/'rgb').glob('*.png'))[0].name;gt=np.array(Image.open(folder/'rgb_gt'/name).convert('RGB'))/255
        imgs=[('GT',gt),('B1 1024x64',np.array(Image.open(reference_images/folder.name/'rgb'/name).convert('RGB'))/255),('B1 4096x8',np.array(Image.open(folder/'rgb'/name).convert('RGB'))/255)]
        f,axes=plt.subplots(2,3,figsize=(12,7))
        for j,(label,img) in enumerate(imgs):
            axes[0,j].imshow(img);axes[0,j].set_title(label);axes[1,j].imshow(np.abs(img-gt).mean(-1),vmin=0,vmax=.3,cmap='inferno');axes[0,j].axis('off');axes[1,j].axis('off')
        f.suptitle(folder.name+' / '+name);f.tight_layout();f.savefig(fig/f'novel_{n}.png');plt.close(f)
    lines=['# B1 4096×8：正式 SIU3R 结果','从头训练4Epoch/4172步；4096Token、每Token8GS，总32768GS。B1参考为1024×64=65536GS，Token数量和总GS预算同时变化，不是固定GS数量的纯Token对照。','|Model|Novel PSNR|SSIM|LPIPS|AbsRel|RMSE|Context PSNR|','|---|---:|---:|---:|---:|---:|---:|']
    lines+=['|'+r['arm']+'|'+'|'.join(f'{float(r[k]):.6f}' for k in [*KEYS,'context_psnr'])+'|' for r in comparison]
    lines+=['逐房间配对置信区间：'+json.dumps(paired,ensure_ascii=False),'同一冻结VGGT、超点构建、RGB损失、数据顺序、分辨率、global batch8、优化器和SIU3R PNG/depth scale-shift协议；历史已完成模型结果直接复用，单种子限制保留。','TensorBoard: '+cfg['tensorboard_alias']+'；独立评测只写siu3r_epoch4/*的4172步点，train/psnr_novel为训练目标视图。']
    (doc/'REPORT_ZH.md').write_text('\n\n'.join(lines)+'\n');write(run/'COMPLETE.json',dict(status='PASSED',report=str(doc/'REPORT_ZH.md'),gaussians=32768,token_count=4096,children=8));write(doc/'RESULTS.json',dict(status='PASSED',comparison=comparison,paired=paired))

if __name__=='__main__':main()
