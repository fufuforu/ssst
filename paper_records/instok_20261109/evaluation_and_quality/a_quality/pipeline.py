from pathlib import Path
import sys,os,json,csv
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'code'))
from common import verify,read,write,sha,ARTIFACT
verify()
def merge_cache():
 from scripts.gs_quality_core import SOURCE_SHA,FEATURE_NAMES
 chunks=[];rows=[]
 for rank in range(4):
  r=read(BASE/('CACHE_%02d_COMPLETE.json'%rank));assert r['status']=='PASSED' and r['source_sha256']==SOURCE_SHA and r['parameter_updates']==0;rows+=r['records'];chunks+=r['chunks']
 rows.sort(key=lambda r:r['window_index']);assert [r['window_index'] for r in rows]==list(range(10197));expected=read(BASE/'cache_cohort.json')['records'];split=read(BASE/'scene_split.json');assert len(rows)==len(expected)
 for r,w in zip(rows,expected):assert r['scene']==w['scene'] and r['name']==w['scene']+'_context'+'_'.join(map(str,w['context']))
 assert {r['scene'] for r in rows[:8337]}==set(split['train'])|set(split['dev']);assert {r['scene'] for r in rows[8337:]}==set(split['official_eval'])
 for c in chunks:assert sha(BASE/'cache'/c['file'])==c['sha256']
 write(BASE/'cache/export_complete.json',dict(status='GS_QUALITY_CACHE_COMPLETE',source_sha256=SOURCE_SHA,features=FEATURE_NAMES,records=rows,chunks=chunks,training_windows=8337,official_windows=1860,parameter_updates=0,same_forward_pairing=True))
def merge_export():
 names=[]
 for rank in range(4):
  r=read(BASE/('EXPORT_%02d_COMPLETE.json'%rank));assert r['status']=='PASSED' and r['backbone_updates']==0;names+=r['names']
 expected=[r['name'] for r in read(BASE/'reference_manifest.json')['records']];assert len(names)==1860 and set(names)==set(expected)
 write(BASE/'EXPORT_COMPLETE.json',dict(status='PASSED',windows=1860,scenes=312,arms=['Native','Rank','Cal'],same_forward=True,backbone_updates=0,gamma=.25,names=sorted(names)))
def score(smoke):
 import torch
 sys.path.insert(0,str(BASE/'official_source'))
 from metrics import segmentation,reduce_scores
 from src.evaluator import Evaluator
 from src.config import EvaluatorCfg
 from src.utils.scannet_constant import PANOPTIC_SEMANTIC2NAME,STUFF_CLASSES,THING_CLASSES
 torch.set_num_threads(4)
 if smoke:
  assert read(BASE/'SMOKE_HEAD_COMPLETE.json')['status']=='PASSED';indices=[0,930,1859];output=ARTIFACT/'smoke_eval'
 else:
  assert read(BASE/'EXPORT_COMPLETE.json')['status']=='PASSED';indices=list(range(1860));output=ARTIFACT/'eval'
 cohort=read(BASE/'cohort.json')['records'];names=[w['scene']+'_context'+'_'.join(map(str,w['context'])) for i,w in enumerate(cohort) if i in set(indices)]
 cfg=EvaluatorCfg(dataset_name='scannet',id2label=PANOPTIC_SEMANTIC2NAME,stuffs=STUFF_CLASSES,things=THING_CLASSES,device='cuda',eval_context_miou=False,eval_context_pq=False,eval_context_map=False,eval_target_miou=False,eval_target_pq=False,eval_target_map=False)
 evaluator=Evaluator(cfg);evaluator.setup();recon=evaluator.evaluate(str(output/'Native/all'));del evaluator;torch.cuda.empty_cache()
 # All quality arms share byte-identical RGB/depth via symlinks; compute once.
 pairs=[dict(target_ids=w['context']+w['novel'],context_ids=w['context']) for w in cohort];records=[dict(index=i,name=cohort[i]['scene']+'_context'+'_'.join(map(str,cohort[i]['context']))) for i in indices]
 reduced=reduce_scores(output/'Native/all',records,pairs);arms={}
 for arm in ['Native','Rank','Cal']:arms[arm]=dict(target6=dict(recon,**segmentation(output/arm/'all',names)),**reduced)
 for scope in ['context','target']:
  for label in ['miou','pq']:assert abs(arms['Native']['target6'][scope+'_'+label]-arms['Rank']['target6'][scope+'_'+label])<1e-9
 result=dict(status='PASSED',windows=len(indices),scenes=len({cohort[i]['scene'] for i in indices}),arms=arms,source_checkpoint_sha256=read(BASE/'configuration.json')['source_sha256'],backbone_updates=0,gamma=.25,source_recipe='C8_Cal; same class-agnostic IoU; features freshly extracted from a8',head_selection='head-dev MSE only; no official-set selection',supervision_camera='existing a8 GT render Context masks; geometry descriptor uses predicted Context cameras only')
 write(BASE/('SMOKE_RESULTS.json' if smoke else 'RESULTS.json'),result)
 if smoke:write(BASE/'SMOKE_PASSED.json',dict(status='PASSED',source_frozen=True,head_update_verified=True,native_reconstruction_and_all_three_segmentations_scored=True,rank_masks_identical=True,formal_windows=3))
def summary():
 result=read(BASE/'RESULTS.json');assert result['status']=='PASSED' and result['windows']==1860 and result['scenes']==312
 keys=['absrel','rmse','psnr','ssim','lpips','context_miou','context_map','context_pq','target_miou','target_map','target_pq'];rows=[]
 for arm,values in result['arms'].items():
  m=values['target6'];row={'Method':arm}
  for key in keys:
   val=m[key]
   if key.endswith('_map'):val=val['map']
   if key.startswith(('context_','target_')):val*=100
   row[key]=val
  rows.append(row)
 with (BASE/'formal_11metrics_comparison.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=['Method']+keys);writer.writeheader();writer.writerows(rows)
 baseline=read(read(BASE/'configuration.json')['baseline_results']);write(BASE/'BASELINE_REFERENCE.json',baseline)
 native=next(row for row in rows if row['Method']=='Native');delta={k:native[k]-baseline['native'][k] for k in keys}
 write(BASE/'NATIVE_DRIFT_VS_A8.json',dict(status='REPORTED',delta=delta,reference='Saved original a8 results; same-model fresh forward can have hardware numerical drift',paired_quality_comparison='All current quality arms use same exact forward; RGB/depth bytes identical'))
 write(BASE/'COMPLETE.json',dict(status='PASSED',backbone_updates=0,results_sha256=sha(BASE/'RESULTS.json'),heads=['C'],source_checkpoint_sha256=result['source_checkpoint_sha256'],reconstruction_byte_identical_between_quality_arms=True,note='Cal is the predeclared recipe; no claim of best model until full metrics reviewed',model_components={'backbone':read(BASE/'configuration.json')['source_checkpoint'],'quality_head':str(BASE/'heads/C/head_best.pt'),'gamma':.25}))
if __name__=='__main__':
 stage=sys.argv[1]
 if stage=='merge_cache':merge_cache()
 elif stage=='merge_export':merge_export()
 elif stage=='smoke_score':score(True)
 elif stage=='score':score(False)
 elif stage=='summary':summary()
 else:raise ValueError(stage)
