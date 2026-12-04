import csv,json,sys,math
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));from selected_metrics import scope_metrics,aggregate

def run():
 # Global identities above100 must be included; Stuff/void IDs excluded.
 g=np.full((2,2,2),5);gi=np.ones_like(g);pi=np.full_like(g,200)
 r=scope_metrics(g,pi,g,gi);assert r['T_mIoU_sum']==1 and r['T_SR_sum']==1
 # Class gates are independently defined for the two metrics.
 r=scope_metrics(np.full_like(g,6),pi,g,gi);assert r['T_mIoU_sum']==0 and r['T_SR_sum']==1
 # A single predicted ID may be used by both GT objects, fixed over views.
 gs=np.array([[[5,5]],[[5,5]]]);gi=np.array([[[1,2]],[[1,2]]]);pi=np.full_like(gi,200)
 r=scope_metrics(gs,pi,gs,gi);assert r['T_mIoU_sum']==1 and r['T_SR_sum']==2
 # Predicted mask remains nonempty in a GT-visible view even at wrong pixels.
 gs=np.array([[[5,0]],[[5,0]]]);gi=np.array([[[1,0]],[[1,0]]]);pi=np.array([[[200,200]],[[0,200]]]);ps=np.where(pi,5,0)
 r=scope_metrics(ps,pi,gs,gi);assert r['T_mIoU_sum']==.25 and r['T_SR_sum']==1
 # GT void FP and per-frame absent-class handling match the adopted definition.
 r=scope_metrics(np.array([[[5,5]]]),np.array([[[1,1]]]),np.array([[[5,0]]]),np.array([[[1,0]]]))
 assert r['semantic_frames'][0]['mIoU18']==.5
 zero=np.zeros((2,2,2),dtype=int);r=scope_metrics(zero,zero,zero,zero)
 assert r['num_GT_objects']==0 and all(f['mIoU18'] is None for f in r['semantic_frames'])
 # Nontrivial real-data oracle: same SIU3R prediction maps as prior independent replay.
 parent=Path('/space/mawb/siu3r_2view_metric_alignment_20261202_v2');audit=Path('/space/mawb/siu3r_all6_metric_audit_20261202_v3')
 lookup={}
 with (audit/'OBJECTS.csv').open() as f:
  for row in csv.DictReader(f):lookup[(int(row['index']),int(row['gt_instance']))]=row
 pairs=json.loads((parent/'protocol/val_pair.json').read_text())
 indices=[0,63,140,470,562,930,1025,1859]
 for index in indices:
  row=pairs[index];npz=np.load(parent/f'run/predictions/{index:05d}.npz');ps=npz['semantic'];pi=npz['instance'];gs=[];gi=[]
  for frame in row['target_ids']:
   a=np.asarray(Image.open(parent/'dataset_snapshot/val'/row['scan']/'panoptic'/f'{frame}.png')).astype(np.int64);packed=a[...,0]+256*a[...,1]+65536*a[...,2];gs.append(packed//1000);gi.append(packed%1000)
  r=scope_metrics(ps,pi,np.stack(gs),np.stack(gi))
  for o in r['objects']:
   old=lookup[(index,o['gt_instance'])]
   assert math.isclose(o['T_mIoU'],float(old['class_aware_reuse_t_miou']),abs_tol=1e-12)
   assert o['T_SR']==int(old['best_query_reuse_t_sr'])
  saved=json.loads((parent/f'run/records/{index:05d}.json').read_text())['scopes']['all_target6']['semantic_frames']
  for f,old in zip(r['semantic_frames'],saved):
   vals=[i/u for i,u in zip(old['intersections'][2:],old['unions'][2:]) if u]
   assert f['mIoU18'] is None if not vals else math.isclose(f['mIoU18'],sum(vals)/len(vals),abs_tol=1e-12)
 # Aggregate by object count, not by clip; All6 RGB remains separately scoped.
 records=[]
 for index,count in enumerate([1,3]):
  scopes={}
  for name,n in [('context2',2),('novel4',4),('all_target6',6)]:
   gt=np.tile(np.array([[[1,0],[0,0]]] if count==1 else [[[1,2],[3,0]]]),(n,1,1));gs=np.where(gt>0,5,0)
   pred=gt if index==0 else np.zeros_like(gt);ps=gs if index==0 else np.zeros_like(gs)
   row=scope_metrics(ps,pred,gs,gt)
   row['rgb_frames']=[dict(psnr=10+10*index+(5 if name=='all_target6' else 0),ssim=.8,png_fixed1_psnr=10.,png_fixed1_ssim=.8,png_original_default_psnr=10.,png_original_default_ssim=.8)]*n
   scopes[name]=row
  records.append(dict(scopes=scopes))
 combined=aggregate(records)
 assert combined['all_target6']['T_mIoU']==combined['all_target6']['T_SR']==.25
 assert combined['all_target6']['psnr']==20 and combined['context2']['psnr']==15
 result=dict(passed=True,native_ID256_supported=True,class_gate_independent=True,fixed_ID_reuse=True,full_masks_and_void_FP=True,
  empty_GT_undefined=True,real_SIU3R_v4_protocol_oracle=True,object_weighted_aggregation=True,all6_RGB_scope=True,oracle_indices=indices)
 (ROOT/'CPU_METRIC_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':run()
