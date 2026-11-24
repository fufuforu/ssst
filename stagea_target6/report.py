import json,csv,math,os
from pathlib import Path
ROOT=Path(os.environ.get('A2_TARGET6_REPO',Path(__file__).resolve().parents[1]))
RUN=ROOT/'experiments/a2_siu3r_target6_20261124_v1'
BASE=ROOT/'experiments/stage_a2_next_20261124_v1/baseline256_fresh4/B1/siu3r'
def read(p):return json.loads(p.read_text())
def build():
 ref=read(BASE/'RESULTS.json');assert ref['checkpoint_sha256']=='2eb83d98a12779bd763a99d632043f92f09c1d79c929cd8ad7211b90aba530fe'
 rows=[dict(metric='Target6 '+k,result=(ref['context'][k]+2*ref['novel'][k])/3,status='COMPLETE') for k in ['absrel','rmse','psnr','ssim','lpips']]
 for key in ['miou','map','pq']:
  value=ref['novel']['context_'+key];value=value['map'] if isinstance(value,dict) else value;rows.append(dict(metric='Context2 '+key,result=value,status='COMPLETE'))
 scored=RUN/'target6_segmentation.json';r=read(scored)['result'] if scored.exists() else None
 for key in ['miou','map','pq']:
  value=r['target_'+key] if r else None;value=value['map'] if isinstance(value,dict) else value;rows.append(dict(metric='Target6 '+key,result=value,status='COMPLETE' if r else 'PENDING_TARGET6_SCORING'))
 if r:
  for key in ['miou','map','pq']:
   a=r['context_'+key];b=ref['novel']['context_'+key];a=a['map'] if isinstance(a,dict) else a;b=b['map'] if isinstance(b,dict) else b
   assert abs(a-b)<1e-5,('Context2 changed unexpectedly',key,a,b)
  assert all(math.isfinite(v['result']) for v in rows)
 with (RUN/'PAPER_ALIGNED_11.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=['metric','result','status']);w.writeheader();w.writerows(rows)
 data=dict(status='COMPLETE' if r else 'PARTIAL_PENDING_TARGET6_SEGMENTATION',checkpoint_sha256=ref['checkpoint_sha256'],metrics=rows,reconstruction_aggregation='Exact per-image means over6=Context2/3+Novel4*2/3; no averaging segmentation metrics',segmentation_scale='0 to1 as paper',target_views='Context2 canonical viewpoints rendered through3D plus4 additional viewpoints',no_training_or_new_inference=True)
 (RUN/'PAPER_ALIGNED_11.json').write_text(json.dumps(data,indent=2)+'\n')
 text=['A2 epoch4 /4096x16 /256D; paper-aligned Target6; semantic/instance/panoptic values0–1.','| Metric | Result |','|---|---:|']+[f"|{v['metric']}|{v['result']:.6f}|" if v['result'] is not None else f"|{v['metric']}|Pending scoring|" for v in rows]
 (RUN/'PAPER_ALIGNED_11.md').write_text('\n'.join(text)+'\n')
 return data
if __name__=='__main__':build()
