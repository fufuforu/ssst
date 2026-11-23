"""Historical B0 SIU3R scores + unchanged official scoring of fresh B1/B2 exports."""
from pathlib import Path
import argparse,csv,hashlib,json,math,os,shutil,subprocess,sys

PIN='8ea80166be76854f938e90521f1a5b688b755c87'
TRAINPY='/space/mawb/anaconda3/envs/tokengs/bin/python'
SCOREPY='/space/mawb/SIU3R/.venv_gpu_v4/bin/python'
BASE=Path('/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/qpanchor1_instok_numericfix_20261102_v4')
KEYS=('psnr','ssim','lpips','absrel','rmse')


def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix('.tmp');temp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(p)
def csvwrite(p,rows):
 with Path(p).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def baseline():
 result=read(BASE/'adapted/RESULTS.json')
 assert result['status']=='PASSED' and result['checkpoint_sha256']=='b94408a7289dbaf0c490490411c3881fbbc26dde50075b26c8368425c03036fa'
 assert result['training_epochs']==4 and result['windows']==1860 and result['scenes']==312
 assert result['novel']['official_evaluator_used'] and result['novel']['siu3r_commit']==PIN
 novel=result['novel']['result']
 context={k:3*result['native'][k]-2*novel[k] for k in KEYS}
 return dict(status='PASSED',arm='B0',official_evaluator_used=True,siu3r_commit=PIN,novel=novel,context=context,
     checkpoint_sha256=result['checkpoint_sha256'],windows=1860,training_epochs=4,
     result_source=str(BASE/'adapted/RESULTS.json'),reused_historical_results=True,
     context_aggregation='derived from original all6 and novel4 per-view means: context2=3*all6-2*novel4')


def tb(run,result):
 from torch.utils.tensorboard import SummaryWriter
 config=read(run/'tensorboard_comparison/CONFIGURATION.json')
 with SummaryWriter(config['paths'][result['arm']]) as writer:
  for split in ('novel','context'):
   for key in KEYS:writer.add_scalar(f'siu3r_epoch4/{split}_{key}',result[split][key],4172)
  writer.add_text('protocol/primary_evaluation','Official SIU3R commit '+PIN+'; original PNG RGB/depth export; official depth scale+shift. B0 reuses historical completed Epoch4 scores. siu3r_epoch4 is the primary comparison.',4172)
  writer.flush()
 write(run/'tensorboard_comparison'/f'SIU3R_EXPORT_{result["arm"]}.json',result)


def subset(export,output,split):
 records=read(export/'evaluation/export_complete.json')['records'];assert len(records)==1860
 output.mkdir(exist_ok=False)
 for record in records:
  name=record['name'];scene=name.split('_context')[0]
  frames=record['frame_ids'][2:] if split=='novel' else record['frame_ids'][:2]
  assert len(frames)==(4 if split=='novel' else 2)
  for sub in ('rgb','rgb_gt','depth','depth_gt'):
   dest=output/name/sub;dest.mkdir(parents=True)
   for frame in frames:
    file=f'{scene}_{frame}.png';source=export/'evaluation/all'/name/sub/file;assert source.is_file()
    (dest/file).symlink_to(os.path.relpath(source,dest))


def export(run,arm,stage):
 code=run/'model_code';sys.path.insert(0,str(code))
 from scripts.instok_adapt_pipeline import validate
 cfg=read(run/arm/'configuration.json');validate(run/arm,cfg)
 output=run/arm/'siu3r';(output/'evaluation').mkdir(parents=True,exist_ok=False)
 env=dict(os.environ,SP_BASE_CODE=str(code),SP_ARM=arm,SP_REFERENCE_MANIFEST=str(BASE/'reference_manifest.json'))
 command=[TRAINPY,'-m','torch.distributed.run','--standalone','--nproc_per_node=4','--',str(stage/'export_original.py'),str(run/arm),str(output/'evaluation')]
 subprocess.run(command,cwd=code,env=env,check=True)
 receipt=read(output/'evaluation/export_complete.json');assert receipt['windows']==1860 and receipt['parameter_updates']==0
 write(output/'EXPORT_COMPLETE.json',dict(status='PASSED',windows=1860,exporter='original B0 exporter with only model installer/config path adaptation',parameter_updates=0))


def score(run,arm):
 output=run/arm/'siu3r';assert read(output/'EXPORT_COMPLETE.json')['status']=='PASSED'
 assert subprocess.check_output(['git','-C','/space/mawb/SIU3R','rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C','/space/mawb/SIU3R','status','--porcelain','--','src'],text=True).strip()
 script=run/'model_code/scripts/invoke_siu3r_official_evaluator.py';result=dict(status='PASSED',arm=arm,official_evaluator_used=True,siu3r_commit=PIN,windows=1860,training_epochs=4,reused_historical_results=False)
 for split in ('novel','context'):
  path=output/split;subset(output,path,split)
  subprocess.run([SCOREPY,str(script),'--eval-path',str(path),'--output',str(output/f'{split}_metrics.json'),'--recon-only','--device','cuda:0'],cwd=run/'model_code',check=True)
  metric=read(output/f'{split}_metrics.json');assert metric['official_evaluator_used'] and metric['siu3r_commit']==PIN
  result[split]=metric['result'];assert all(math.isfinite(float(result[split][k])) for k in KEYS)
 result['checkpoint_sha256']=read(output/'FINAL_CHECKPOINT_FROZEN.json')['sha256']
 write(output/'RESULTS.json',result);write(output/'FORMAL_COMPLETE.json',dict(status='PASSED',windows=1860,protocol=PIN))
 tb(run,result)


def frame_rows(run,arm):
 if arm=='B0':roots=dict(novel=BASE/'workspace/score_74462/GT/eval/novel',context=BASE/'workspace/score_74462/GT/eval/evaluation/all')
 else:roots={split:run/arm/'siu3r'/split for split in ('novel','context')}
 rows=[]
 for split,root in roots.items():
  for folder in sorted(root.iterdir()):
   if not folder.is_dir():continue
   context=set(map(int,folder.name.split('_context')[1].split('_')))
   depth={r['item']:r for r in read(folder/'depth_scores.json')}
   for record in read(folder/'render_scores.json'):
    frame=int(record['item'].rsplit('_',1)[-1].split('.')[0])
    if split=='context' and frame not in context:continue
    if split=='novel':assert frame not in context
    rows.append(dict(arm=arm,room=folder.name.split('_')[0],window=folder.name,split=split,frame=frame,**{k:record[k] for k in ('psnr','ssim','lpips')},**{k:depth[record['item']][k] for k in ('absrel','rmse')}))
 assert len(rows)==1860*6 and len({r['window'] for r in rows})==1860
 return rows


def summary(run):
 import numpy as np
 doc=Path(read(run/'B1/configuration.json')['report_directory'])
 # Retain the already-scheduled diagnostic outputs and real figures as secondary artifacts.
 subprocess.run([TRAINPY,'-m','sprecon.report','--run',str(run)],cwd=run/'source',check=True)
 archive=doc/'DIAGNOSTICS';archive.mkdir(exist_ok=True)
 for name in ('REPORT_ZH.md','MODEL_COMPARISON.csv','PER_ROOM_RESULTS.csv','PER_VIEW_RESULTS.csv','PAIRED_CONFIDENCE_INTERVALS.json'):
  shutil.move(str(doc/name),str(archive/name))
 results=[baseline()]+[read(run/arm/'siu3r/RESULTS.json') for arm in ('B1','B2')]
 comparison=[dict(arm=r['arm'],**{k:r['novel'][k] for k in KEYS},context_psnr=r['context']['psnr'],protocol='SIU3R official / PNG / depth scale-shift') for r in results]
 rows=[]
 for arm in ('B0','B1','B2'):rows+=frame_rows(run,arm)
 rooms=[]
 for arm in ('B0','B1','B2'):
  for room in sorted({r['room'] for r in rows}):
   for split in ('context','novel'):
    values=[r for r in rows if r['arm']==arm and r['room']==room and r['split']==split]
    if values:rooms.append(dict(arm=arm,room=room,split=split,**{key:float(np.mean([r[key] for r in values])) for key in KEYS}))
 rng=np.random.default_rng(20261121);paired={}
 for a,b in [('B1','B0'),('B2','B1'),('B2','B0')]:
  x={r['room']:r['psnr'] for r in rooms if r['arm']==a and r['split']=='novel'};y={r['room']:r['psnr'] for r in rooms if r['arm']==b and r['split']=='novel'};assert x.keys()==y.keys()
  delta=np.array([x[k]-y[k] for k in sorted(x)]);boot=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(10000)])
  paired[a+'-'+b]=dict(mean_view_delta=next(r['psnr'] for r in comparison if r['arm']==a)-next(r['psnr'] for r in comparison if r['arm']==b),mean_room_delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),rooms=len(delta))
 csvwrite(doc/'MODEL_COMPARISON.csv',comparison);csvwrite(doc/'PER_ROOM_RESULTS.csv',rooms);csvwrite(doc/'PER_VIEW_RESULTS.csv',rows);write(doc/'PAIRED_CONFIDENCE_INTERVALS.json',paired)
 lines=['# Superpoint Token 实验：SIU3R正式评测','主协议为与历史B0完全相同的PNG导出、SIU3R官方Evaluator及depth scale+shift；不重新评测B0。Raw米制深度MAE/float RGB只在DIAGNOSTICS中辅助展示。',
 '|Model|Novel PSNR|SSIM|LPIPS|AbsRel|RMSE|Context PSNR|','|---|---:|---:|---:|---:|---:|---:|']
 for row in comparison:lines.append('|'+row['arm']+'|'+'|'.join(f'{row[k]:.6f}' for k in (*KEYS,'context_psnr'))+'|')
 h1=paired['B1-B0']['ci95'][0]>0;h2=paired['B2-B1']['ci95'][0]>0
 decision={(True,True):'初始化和生成均有收益证据，可继续研究，但需独立种子复验。',(True,False):'初始化有证据，当前局部支持生成未证明额外必要性。',(False,True):'收益主要来自局部支持生成，后续应比较更简单支持机制。',(False,False):'未证实收益，核实实现与训练收据后停止当前原型，不追加loss或训练阶段。'}[(h1,h2)]
 lines+=['Q1：匹配B0原始训练与SIU3R评测；B0复用历史Epoch4，B1/B2从头4Epoch，同一冻结VGGT，单种子限制保留。',
 'Q2：超点分布与预算见SUPERPOINT_DISTRIBUTION.json，1024tokens/65536GS。',
 'Q3：B1−B0：'+json.dumps(paired['B1-B0']), 'Q4：B2−B1：'+json.dumps(paired['B2-B1']),
 'Q5：局部支持的真实梯度、扰动、后备比例和extent统计见smoke收据与SUPERPOINT_USAGE.json。',
 'Q6：以上主指标来自独立Novel RGB；训练Context指标或贴近pointmap不替代主结论。',
 'Q7：'+decision+' 同时审视LPIPS及成本，不能只看PSNR。',
 '真实重建图和训练曲线位于FIGURES；输入GT图片哈希由原B0导出器逐窗口核对。历史B0日志与权重未修改。']
 (doc/'REPORT_ZH.md').write_text('\n\n'.join(lines)+'\n')
 manifest=read(doc/'MANIFEST.json');manifest.update(status='SIU3R_TRAINING_AND_EVALUATION_COMPLETE',primary_evaluation_pending=False,primary_protocol=PIN,primary_results=comparison,paired_psnr=paired);write(doc/'MANIFEST.json',manifest)
 write(run/'SIU3R_COMPLETE.json',dict(status='PASSED',report=str(doc/'REPORT_ZH.md')))


def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);p.add_argument('--stage',choices=['baseline','export','score','summary'],required=True);p.add_argument('--arm',choices=['B1','B2','B3']);p.add_argument('--source',type=Path)
 a=p.parse_args();run=a.run.resolve()
 if a.stage=='baseline':
  result=baseline();write(run/'B0/siu3r/RESULTS.json',result);tb(run,result)
 elif a.stage=='export':export(run,a.arm,a.source.resolve())
 elif a.stage=='score':score(run,a.arm)
 else:summary(run)

if __name__=='__main__':main()
