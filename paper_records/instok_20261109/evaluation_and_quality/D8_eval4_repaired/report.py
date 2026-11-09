from support import BASE,read,write,sha
import csv
root=BASE/'fresh4';r=read(root/'RESULTS.json');done=read(root/'SUMMARY_COMPLETE.json');assert r['status']==done['status']=='PASSED';assert r['windows']==1860 and r['scenes']==312
m=r['target8'];keys=['absrel','rmse','psnr','ssim','lpips','context_miou','context_map','context_pq','target_miou','target_map','target_pq'];row={'method':'D from scratch4 continued to8,4096tokens,4view evaluation'}
for k in keys:
 v=m[k];v=v['map'] if isinstance(v,dict) else v;row[k]=v*100 if k.startswith(('context_','target_')) else v
with (root/'formal_11metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['method']+keys);w.writeheader();w.writerow(row)
write(BASE/'COMPLETE.json',dict(status='PASSED',results_sha256=sha(root/'RESULTS.json'),csv_sha256=sha(root/'formal_11metrics.csv'),context_views=4,novel_views=4,target_views=8,checkpoint_sha256=r['checkpoint_sha256'],cumulative_epochs=8,backbone_updates_during_evaluation=0))
