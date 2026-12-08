import json,hashlib,subprocess
from pathlib import Path
import numpy as np
import torch
from ria_common import ROOT,write,digest
from ria_diagnostics import measure,summarize_counts
from selected_metrics import aggregate
torch.set_num_threads(1)
r=ROOT;run=r/'evaluation/run';variants=['B0','B0c','B1','B2','B3']
subprocess.run(['sha256sum','--check','--quiet','SOURCE_SHA256SUMS'],cwd=r,check=True)
train=json.loads((r/'run/TRAIN_COMPLETE.json').read_text());assert train['updates']==4172 and train['world']==8
tr=[json.loads((r/'run'/f'TRAIN_COMPLETE_rank{k}.json').read_text()) for k in range(8)]
assert all(x['passed'] and x['frozen_unchanged'] and x['updates']==4172 and x['head_state_hashes']==tr[0]['head_state_hashes'] for x in tr)
for v in variants[1:]:assert digest(r/'checkpoints'/f'{v}.pt')==train['checkpoints'][v]
coverage=[]
for k in range(8):
 x=json.loads((run/f'COMPLETE_rank{k}.json').read_text());assert x['passed'] and x['world']==8;coverage+=x['indices']
assert sorted(coverage)==list(range(1860)) and len(set(coverage))==1860
assert len(list((run/'records').glob('*.json')))==1860 and len(list((run/'traces').glob('*.pt')))==1860
records=[];prediction_count=0
for i in range(1860):
 x=json.loads((run/f'records/{i:05d}.json').read_text());assert x['index']==i and x['status']=='COMPLETED'
 tracepath=run/f'traces/{i:05d}.pt';assert digest(tracepath)==x['trace_sha256']
 trace=torch.load(tracepath,map_location='cpu',weights_only=False)
 for v in variants:
  assert measure(trace['fixed_labels'],trace['fixed_predictions'][v],256)==x['fixed'][v]
  assert measure(trace['closed'][v]['labels'],trace['closed'][v]['predictions'],256)==x['closed'][v]
  for mode in ['online','final_scene']:
   p=run/f'predictions/{v}/{mode}/{i:05d}.npz';assert digest(p)==x['modes'][v][mode]['prediction_sha256'];prediction_count+=1
 records.append(x)
 if (i+1)%300==0:print('AUDITED',i+1,flush=True)
s=json.loads((run/'SUMMARY.json').read_text())
for v in variants:
 for mode in ['fixed','closed']:assert summarize_counts([x[mode][v] for x in records])==s['variants'][v][mode]
 for mode in ['online','final_scene']:assert aggregate([dict(scopes=x['modes'][v][mode]['scopes']) for x in records])==s['variants'][v]['metrics'][mode]
failed=[str(p) for folder in ['validation','run','evaluation/run'] for p in (r/folder).glob('FAILED*.json')];assert not failed
assert json.loads((r/'validation/BASELINE_REPLAY.json').read_text())['passed']
# Correct original scan-level uncertainty to physical-scene clusters, retaining originals.
physical=lambda scan:scan.split('_')[0]
scenes=sorted({physical(x['scan']) for x in records});groups={scene:[x for x in records if physical(x['scan'])==scene] for scene in scenes}
ci={}
for left,right in [('B1','B0c'),('B2','B1'),('B3','B2')]:
 ci[left+'_vs_'+right]={}
 for name,(num,den) in dict(existing_ID_accuracy=('existing_correct','existing_count'),NEW_precision=('gate_new_tp','gate_pred_new'),NEW_recall=('gate_new_tp','gate_true_new')).items():
  counts={v:np.array([[sum(x['fixed'][v][num] for x in groups[g]),sum(x['fixed'][v][den] for x in groups[g])] for g in scenes],dtype=float) for v in [left,right]}
  rng=np.random.default_rng(42);samples=[]
  for _ in range(1000):
   ix=rng.integers(0,len(scenes),len(scenes));a=counts[left][ix].sum(0);b=counts[right][ix].sum(0)
   if a[1] and b[1]:samples.append(a[0]/a[1]-b[0]/b[1])
  ci[left+'_vs_'+right][name]=np.quantile(samples,[.025,.975]).tolist()
write(r/'validation/RESULT_REVIEW.json',dict(passed=True,train_updates=4172,train_ranks=8,eval_ranks=8,windows=1860,prediction_files_hashed=prediction_count,trace_files_hashed_and_recomputed=1860,all_rank_head_hashes_equal=True,frozen_unchanged=True,checkpoints_hashed=True,source_seal_verified=True,metrics_reaggregated=True,diagnostics_recomputed=True,failed_receipts=failed,B0_all5_metrics_exact_89567=True,fixed_closed_counts_identical=all(x['fixed']==x['closed'] for x in records),scan_clusters=len({x['scan'] for x in records}),physical_scene_clusters=len(scenes),physical_scene_CI95=ci,
 limitations=['Original SUMMARY bootstrap clusters312 scan IDs, not physical scenes; corrected physical-scene intervals attached','B1 records zero geometry placeholders; its geometry availability fields are not applicable','Peak allocated equals across arms because frozen frontend dominates and all heads co-reside; deployment adjustment is an estimate, not isolated deployment measurement']))
print('FINAL_REVIEW_PASSED',len(scenes),json.dumps(ci),flush=True)
