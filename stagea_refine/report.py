"""Three-way paired outcomes; never infer mutual benefit from refiner vs base alone."""
import numpy as np
from stagea_refine.common import *
from stagea_refine.evaluate import protocol

def main():
 out=RUN/'reports';out.mkdir(exist_ok=True);proto=protocol('R1');results={'R0':read(BASE/'B1/siu3r/RESULTS.json')};rows=[]
 assert read(BASE/'B1/siu3r/FORMAL_COMPLETE.json')['status']=='PASSED' and results['R0']['checkpoint_sha256']==CHECKPOINT_SHA
 initial=[read(RUN/a/'refiner_train/COMPLETE.json')['initial_sha256'] for a in ['R1','R2']];assert initial[0]==initial[1]
 for arm in ['R0','R1','R2']:
  run=BASE if arm=='R0' else RUN/arm
  if arm!='R0':
   assert read(run/'B1/siu3r/FORMAL_COMPLETE.json')['status']=='PASSED';results[arm]=read(run/'B1/siu3r/RESULTS.json')
  part=proto.frame_rows(run,'B1')
  for r in part:r['arm']=arm
  rows+=part
 csvwrite(out/'PER_VIEW_RESULTS.csv',rows);write(out/'OFFICIAL_RESULTS.json',results)
 index={(r['arm'],r['window'],r['split'],str(r['frame'])):r for r in rows};assert len(index)==len(rows)==3*11160
 stats=[];rng=np.random.default_rng(20261124)
 for a,b in [('R1','R0'),('R2','R0'),('R2','R1')]:
  for split in ['novel','context']:
   for key in proto.KEYS:
    per={}
    for r in rows:
     if r['arm']!=a or r['split']!=split:continue
     old=index[(b,r['window'],split,str(r['frame']))];per.setdefault(r['room'],[]).append(float(r[key])-float(old[key]))
    d=np.array([np.mean(v) for v in per.values()]);assert len(d)==142;boot=rng.choice(d,(10000,len(d))).mean(1)
    stats.append(dict(comparison=a+'-'+b,split=split,metric=key,rooms=len(d),mean=float(d.mean()),median=float(np.median(d)),ci95=np.quantile(boot,[.025,.975]).tolist()))
 write(out/'PAIRED_ROOM_CI.json',stats)
 costs={};curves={}
 for arm in ['R1','R2']:
  logs=[]
  for rank in range(4):
   assert read(RUN/arm/f'refiner_train/FROZEN_ENDPOINT_rank{rank:02d}.json')['contents_equal']
   rows_log=[__import__('json').loads(line) for line in (RUN/arm/f'refiner_train/updates_rank{rank:02d}.jsonl').read_text().splitlines()];assert len(rows_log)==1043;logs.append(rows_log)
  costs[arm]=dict(trainable_parameters=read(RUN/'configuration.json')['trainable_parameters_per_arm'],base_parameter_updates=0,max_peak_allocated_bytes=max(r['peak_allocated_bytes'] for ll in logs for r in ll),mean_update_seconds=float(np.mean([r['seconds'] for ll in logs for r in ll])),train_seconds=read(RUN/arm/'refiner_train/COMPLETE.json')['seconds'])
  curves[arm]=[dict(update=i+1,loss=float(np.mean([b['loss'] for ll in logs for b in ll[i]['microbatches']])),psnr=float(np.mean([b['psnr'] for ll in logs for b in ll[i]['microbatches']]))) for i in range(1043)]
 write(out/'COSTS.json',costs)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(11,4))
 for arm,curve in curves.items():
  for ax,key in zip(axes,['loss','psnr']):ax.plot([r['update'] for r in curve],[r[key] for r in curve],label=arm,alpha=.7);ax.set(xlabel='Refiner optimizer update',ylabel=key);ax.legend()
 fig.tight_layout();fig.savefig(out/'TRAINING_CURVES.png',dpi=150);plt.close(fig)
 for arm,curve in curves.items():csvwrite(out/(arm+'_TRAINING_CURVE.csv'),curve)
 text=['# A2冻结：一次GS refinement对照','R0原A2 epoch4直接复用评测；R1/R2只训练相同参数量新增模块1epoch，均65536GS、refine1次。主结论看R2−R1；单训练种子。','|组|Novel PSNR|SSIM|LPIPS|对齐AbsRel|对齐RMSE|','|---|---:|---:|---:|---:|---:|']
 for arm,r in results.items():text.append('|'+arm+'|'+'|'.join(f'{r["novel"][k]:.6f}' for k in proto.KEYS)+'|')
 text+=['理解指标来自固定预测membership在更新后GS上的重光栅化，没有重新运行理解Query decoder；不得称为完整双向迭代理解。','与原A2的比较改变了训练曝光和模块容量；R2−R1用于隔离本配方下新增理解条件。共同几何/可见性信息仍可能含源模型训练得到的先验。','训练与部署refiner输入只有Context RGB/K、预测相机与初始GS/预测理解；GT相机和目标RGB只用于监督/评测。空间采样采用中心投影、软深度可见性；没有声称使用精确alpha*T反传归因。','完整配对CI、Context/Novel理解指标和每视图原始统计见同目录JSON/CSV。']
 (out/'RESULTS.md').write_text('\n\n'.join(text)+'\n');write(out/'COMPLETE.json',dict(status='THREE_WAY_FORMAL_COMPLETE',base_retrained=False,base_checkpoint_sha256=CHECKPOINT_SHA,refiner_epochs=1,refine_steps=1))
if __name__=='__main__':main()
