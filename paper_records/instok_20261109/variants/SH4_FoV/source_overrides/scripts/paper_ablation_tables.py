"""Publish scoped paper tables, preserving all original unfiltered formal metrics."""
from pathlib import Path
import json,csv,math,fcntl,os
KEYS=['absrel','rmse','psnr','ssim','lpips','context_miou','context_map','context_pq','target_miou','target_map','target_pq']
GROUPS=[('membership_ablation','Gaussian membership prediction and mask feature construction',['anchor_membership','no_semantic_lifting','no_local_descriptor']),('architecture_ablation','key architectural components',['no_preadaptation','no_geometric_anchor','no_superpoint_query'])]

def read(p):return json.loads(Path(p).read_text())
def atomic(p,text):
 p=Path(p);tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()));tmp.write_text(text);tmp.replace(p)
def scoped(result):return dict(result['native'],**{k:result['novel']['result'][k] for k in ['psnr','ssim','lpips']})
def write_tables(base,full_root):
 base=Path(base);full_root=Path(full_root)
 with (base/'paper_table_write.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  assert read(full_root/'FORMAL_COMPLETE.json')['status']=='PASSED'
  full=read(full_root/'RESULTS.json');assert full['status']=='PASSED' and full['token_count']==1024 and full['context_views']==2
  plan=read(base/'ABLATION_PLAN.json');rows={}
  for arm,item in plan['variants'].items():
   run=base/arm
   if (run/'FORMAL_COMPLETE.json').exists():
    receipt=read(run/'FORMAL_COMPLETE.json');r=read(run/'RESULTS.json')
    assert receipt['status']==r['status']=='PASSED' and receipt['checkpoint_sha256']==r['checkpoint_sha256']
    rows[arm]=dict(method=item['label'],status='COMPLETED',metrics=scoped(r),source=str(run/'RESULTS.json'))
   else:rows[arm]=dict(method=item['label'],status='PENDING',metrics=None)
  rows['full']=dict(method='Full Model',status='COMPLETED_REUSED_BASELINE',metrics=scoped(full),source=str(full_root/'RESULTS.json'))
  for row in rows.values():
   if row['metrics']:assert all(math.isfinite(row['metrics'][k]) for k in KEYS)
  atomic(base/'PAPER_RESULTS.json',json.dumps(dict(rows=rows,metric_scopes=dict(depth='Target6',NVS='Novel4',context='Context2',target='Target6 = Context2 + Novel4')),indent=2)+'\n')
  import io
  stream=io.StringIO();w=csv.writer(stream);w.writerow(['method','status']+KEYS)
  for row in rows.values():w.writerow([row['method'],row['status']]+[row['metrics'][k] if row['metrics'] else 'TBD' for k in KEYS])
  atomic(base/'PAPER_RESULTS.csv',stream.getvalue())
  def values(row):return ['TBD']*11 if not row['metrics'] else [format(row['metrics'][k],'.5f' if k in ['absrel','rmse'] else '.4f') for k in KEYS]
  tex=[];md=['# InstTok adapted baseline4 controlled ablations','','Depth: Target6; NVS: Novel4; Context:2; Target:6 including Context.','','| Method | '+' | '.join(KEYS)+' |','|---|'+'---:|'*11]
  for row in rows.values():md.append('| '+row['method']+' | '+' | '.join(values(row))+' |')
  for label,caption,arms in GROUPS:
   tex += [r'\begin{table*}[!t]',r'\centering',r'\caption{Ablation study of '+caption+r' on ScanNet under the 2-view evaluation protocol. Depth is evaluated on Target6; novel view synthesis on Novel4. Target6 includes Context2 and Novel4.}',r'\label{tab:'+label+'}',r'\resizebox{\textwidth}{!}{',r'\begin{tabular}{l|cc|ccc|ccc|ccc}',r'\toprule',r'& \multicolumn{5}{c|}{\textbf{3D Reconstruction}} & \multicolumn{6}{c}{\textbf{Scene Understanding}} \\',r'\cmidrule(lr){2-6}\cmidrule(lr){7-12}',r'& \multicolumn{2}{c|}{Depth Estimation} & \multicolumn{3}{c|}{Novel View Synthesis} & \multicolumn{3}{c|}{Context Views} & \multicolumn{3}{c}{Target Views} \\',r'\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}',r'Method & AbsRel$\downarrow$ & RMSE$\downarrow$ & PSNR$\uparrow$ & SSIM$\uparrow$ & LPIPS$\downarrow$ & mIoU$\uparrow$ & mAP$\uparrow$ & PQ$\uparrow$ & mIoU$\uparrow$ & mAP$\uparrow$ & PQ$\uparrow$ \\',r'\midrule']
   for arm in arms:tex.append(rows[arm]['method']+' & '+' & '.join(values(rows[arm]))+r' \\')
   tex += [r'\midrule',r'\textbf{Full Model} & '+' & '.join(values(rows['full']))+r' \\',r'\bottomrule',r'\end{tabular}',r'}',r'\end{table*}','']
  atomic(base/'PAPER_TABLES.tex','\n'.join(tex));atomic(base/'PAPER_RESULTS.md','\n'.join(md)+'\n')
