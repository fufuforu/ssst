"""Fresh same-model GS32/Token256 pairs, frozen a8, native fixed GT render protocol."""
from pathlib import Path
import sys,os,json
BASE=Path(__file__).resolve().parent;ROOT=BASE/'code';sys.path.insert(0,str(ROOT))
from common import verify,read,write,sha,ARTIFACT
verify()
from scripts.gs_quality_runtime import prepare_pinned_runtime
RUNTIME=prepare_pinned_runtime(ROOT)
import torch
from scripts.gs_quality_core import geometry_features,GSQualityHead,FEATURE_NAMES,SOURCE_SHA,POLICY
from scripts.frozen_iou_head_core import context_iou_targets,atomic_save,make_reranked_pair
from scripts.instok_tokenonly_data import build_batch
from scripts.eval_object_locus_frozen_vggt_posefree_v1 import _official_export_view
from scripts.export_object_locus_v3_set_official import write_official_pair,assemble_panoptic
from scripts.reciprocity_panoptic import write_official_pair as write_calibrated
from scripts.evaluate_ssst_validation import save_rgb,save_depth
from scripts.scannet_data_snapshot import verify_job_snapshot

CFG=read(BASE/'configuration.json')
def windows():return read(BASE/'cache_cohort.json')['records']
def load_model():
 from tokengs.models.instok_tokenonly import InstTokTokenOnly
 from tokengs.models.unified_superpoints import UnifiedQueryConfig
 from tokengs.options import config_defaults
 from scripts.native_joint4_support import task_state
 from scripts.canonical_sam_cache import install_caches
 verify_job_snapshot(CFG);assert sha(CFG['source_checkpoint'])==SOURCE_SHA
 torch.cuda.set_device(0);torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 saved=torch.load(CFG['source_checkpoint'],map_location='cpu',mmap=True,weights_only=False)
 assert saved['meta']['code_sha']==CFG['source_code_sha'] and saved['meta']['cumulative_epochs']==8
 opt=config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=6)
 model=InstTokTokenOnly(opt,config=UnifiedQueryConfig(**saved['meta']['config']),scene_scale_head=False,adaptation_config=CFG).cuda()
 state=task_state(model);assert set(state)==set(saved['model']) and len(state)==760
 with torch.no_grad():
  for k,t in state.items():assert t.shape==saved['model'][k].shape and t.dtype==saved['model'][k].dtype;t.copy_(saved['model'][k])
 del saved;model.requires_grad_(False).eval();model._anchor_smoke=False;install_caches(model,CFG['readonly_frozen_cache'],cfg=CFG)
 return model,opt

from scripts.instok_quality_inference import bounded_features

def candidates(out):
 p=out['p_class'][0];return out['instance_eligible']&(p.argmax(-1)!=18)&(p[:,:18].max(-1).values>=.05)

def save_native(out,batch,w,root,ref):
 write_official_pair(out,batch,w,root,target_frames='all');name=w['scene']+'_context'+'_'.join(map(str,w['context']));pair=root/name
 for sub in ['rgb','rgb_gt','depth','depth_gt']:(pair/sub).mkdir(exist_ok=True)
 frames=batch['frame_ids'][0].cpu().tolist();assert frames==ref['frames']
 for v,f in enumerate(frames):
  fn=w['scene']+'_'+str(f)+'.png';save_rgb(pair/'rgb'/fn,out['render']['images_pred'][0,v]);save_rgb(pair/'rgb_gt'/fn,batch['images_all'][0,v]);save_depth(pair/'depth'/fn,out['render']['depths_pred'][0,v]/.15);save_depth(pair/'depth_gt'/fn,batch['depth_gt_m_all'][0,v])
 hashes={sub:[[p.name,sha(p)] for p in sorted((pair/sub).glob('*.png'))] for sub in ['rgb_gt','depth_gt','context_seg_gt','target_seg_gt']};assert hashes==ref['hashes']
 return pair

def cache(smoke):
 model,opt=load_model();versions={n:p._version for n,p in model.named_parameters()};rank=int(os.environ.get('SLURM_ARRAY_TASK_ID','0'));rows=[];chunks=[];current=[]
 scope='smoke' if smoke else 'cache';root=ARTIFACT/scope;root.mkdir(parents=True,exist_ok=True)
 if not smoke:assert read(BASE/'SMOKE_PASSED.json')['status']=='PASSED'
 native=ARTIFACT/('smoke_eval' if smoke else 'eval')/'Native'/'all';refs={r['name']:r for r in read(BASE/'reference_manifest.json')['records']}
 allwindows=windows();indices=[0,8337,9267,10196] if smoke else list(range(rank,len(allwindows),4))
 def flush():
  if not current:return
  path=root/('rank%02d_chunk%03d.pt'%(rank,len(chunks)));assert not path.exists();atomic_save(path,dict(records=list(current),source_sha256=SOURCE_SHA,features=FEATURE_NAMES,policy=POLICY));chunks.append(dict(file=path.name,sha256=sha(path),windows=len(current)));current.clear()
 with torch.no_grad():
  for i in indices:
   w=allwindows[i];batch=build_batch(opt,w,'cuda',training=False);pred=model.generate_unposed(batch['images_input'],batch['generation_intrinsics'])
   # All features computed using generation's predicted cameras only, BEFORE GT target construction.
   token=pred['unified_query'][0];geo=bounded_features(pred);n=len(token);assert token.shape==(n,256) and geo.shape==(n,32)
   if i>=8337:out=_official_export_view(model.render_generated_gt(pred,batch))
   else:
    from scripts.unposed_gt_protocol import gt_decoder
    out=model.render_gt_features(pred,gt_decoder(batch,2));out.update(p_class=pred['p_class'],num_thing_queries=n)
   keep=candidates(out);truth,check=context_iou_targets(out,batch['semantic_label_all'][0,:2],batch['instance_label_all'][0,:2]);assert torch.equal(keep,check)
   ids=(keep.nonzero().flatten()+1).cpu().tolist();name=w['scene']+'_context'+'_'.join(map(str,w['context']))
   from scripts.gs_quality_core import view_gt_diagnostics
   _,ins,_=assemble_panoptic(out);diag=view_gt_diagnostics(ins[:2],batch['semantic_label_all'][0,:2],batch['instance_label_all'][0,:2],n)[keep]
   row=dict(window_index=i,part='training' if i<8337 else 'official',name=name,scene=w['scene'],query_ids=ids,raw_queries=n,token=token[keep].float().cpu(),geo=geo[keep].float().cpu(),target=truth[keep].cpu(),view_gt_diagnostics=diag.cpu())
   if i>=8337:
    ref=refs[name];assert sha_bytes(batch['images_all'].float())==ref['input_rgb_sha256'];save_native(out,batch,w,native,ref)
    selected=torch.cat((keep.nonzero().flatten(),torch.tensor([n,n+1],device='cuda')))
    packed=dict(selected_channels=selected.cpu(),region_mass=out['region_mass'][:,:,selected].float().cpu(),p_class=out['p_class'].float().cpu(),instance_eligible=out['instance_eligible'].cpu(),alpha=out['alpha'].float().cpu(),raw_semantic=out['semantic_scores'].argmax(2).byte().cpu(),query_ids=ids,source_sha256=SOURCE_SHA)
    path=root/'official'/('%05d.pt'%i);assert not path.exists();atomic_save(path,packed);row.update(official_forward_file=str(path.relative_to(root)),official_forward_sha256=sha(path))
   assert torch.isfinite(row['target']).all();current.append(row);rows.append({k:row[k] for k in ['window_index','part','name','scene','query_ids']})
   if len(current)==50:flush()
   write(BASE/('%s_progress_%02d.json'%(scope,rank)),dict(completed=len(rows),total=len(indices),last=name))
   print(json.dumps(dict(index=i,completed=len(rows),queries=n,candidates=len(ids),peak=torch.cuda.max_memory_allocated())),flush=True)
   del pred,out,batch,token,geo,truth,diag,ins
  flush()
 assert all(not p.requires_grad and p.grad is None and p._version==versions[n] for n,p in model.named_parameters())
 write(BASE/('SMOKE_CACHE_COMPLETE.json' if smoke else 'CACHE_%02d_COMPLETE.json'%rank),dict(status='PASSED',records=rows,chunks=chunks,parameter_updates=0,source_sha256=SOURCE_SHA))
 if smoke:
  del model;torch.cuda.empty_cache();smoke_head(root,native,rows)

def sha_bytes(t):
 import hashlib
 return hashlib.sha256(t.cpu().contiguous().numpy().tobytes()).hexdigest()

def reconstruct(p,device):
 n=p['p_class'].shape[1];r=torch.zeros(1,6,n+2,256,256,device=device);r[:,:,p['selected_channels'].to(device)]=p['region_mass'].to(device)
 sem=torch.nn.functional.one_hot(p['raw_semantic'].long().to(device),20).permute(0,1,4,2,3).float()
 return dict(region_mass=r,p_class=p['p_class'].to(device),instance_eligible=p['instance_eligible'].to(device),alpha=p['alpha'].to(device),semantic_scores=sem)

def calibrate(row,score,cache_root,native,dest,opt):
 path=cache_root/row['official_forward_file'];assert sha(path)==row['official_forward_sha256'];p=torch.load(path,map_location='cpu',weights_only=False);assert p['source_sha256']==SOURCE_SHA and p['query_ids']==row['query_ids']
 out=reconstruct(p,'cuda');ids=torch.tensor(row['query_ids'],device='cuda',dtype=torch.long)-1;s=torch.zeros(row['raw_queries'],device='cuda');s[ids]=score.to('cuda');factor=torch.ones_like(s)
 if len(ids):factor[ids]=(s[ids]/s[ids].mean().clamp_min(1e-6)).clamp(.5,2).pow(.25)
 w=windows()[row['window_index']];batch=build_batch(opt,w,'cuda',training=False)
 # Calibrated semantic PNG writer never consults RGB render, so no duplicate reconstruction tensors needed.
 out['render']={};name=row['name'];source=native/name
 make_reranked_pair(source,dest/'Rank'/'all'/name,s)
 # Rebuilding all selected channels must reproduce exact native segmentation, even when dropped candidates are zero-filled.
 sem,ins,_=assemble_panoptic(out)
 from PIL import Image
 import numpy as np
 for v,f in enumerate(batch['frame_ids'][0].cpu().tolist()):
  old=np.asarray(Image.open(source/'target_seg_pred'/(w['scene']+'_pred'+str(f)+'.png'))).astype('int64');packed=old[...,0]+256*old[...,1]+65536*old[...,2]
  expected=torch.where(sem[v]<20,sem[v]+1,0)*1000+ins[v];assert np.array_equal(expected.cpu().numpy(),packed)
 out['semantic_quality_factor']=factor;write_calibrated(out,batch,w,dest/'Cal'/'all',target_frames='all',score_override=s)
 for sub in ['rgb','rgb_gt','depth','depth_gt']:(dest/'Cal'/'all'/name/sub).symlink_to((source/sub).resolve(),target_is_directory=True)
 for sub in ['context_seg_gt','target_seg_gt']:
  assert [(x.name,sha(x)) for x in sorted((source/sub).glob('*.png'))]==[(x.name,sha(x)) for x in sorted((dest/'Cal'/'all'/name/sub).glob('*.png'))]

def smoke_head(root,native,records):
 rows=[]
 for p in sorted(root.glob('rank00_chunk*.pt')):rows.extend(torch.load(p,map_location='cpu',weights_only=False)['records'])
 torch.manual_seed(31415);head=GSQualityHead('C');assert sum(p.numel() for p in head.parameters())==74753
 t=torch.cat([r['token'] for r in rows]);g=torch.cat([r['geo'] for r in rows]);y=torch.cat([r['target'] for r in rows]);assert len(t)>0
 mean=g.mean(0);std=g.std(0).nan_to_num(1.).clamp_min(1e-4);g=((g-mean)/std).clamp(-10,10)
 opti=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001);before=head.net[-1].weight.clone();loss=(head(t,g)-y).square().mean();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opti.step();assert not torch.equal(before,head.net[-1].weight)
 from tokengs.options import config_defaults
 opt=config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=6)
 for r in rows:
  if r['part']=='official':calibrate(r,head(r['token'],((r['geo']-mean)/std).clamp(-10,10)).detach(),root,native,ARTIFACT/'smoke_eval',opt)
 write(BASE/'SMOKE_HEAD_COMPLETE.json',dict(status='PASSED',head_parameters=74753,head_updates=1,backbone_updates=0,formal_windows=3,loss=float(loss),weights_discarded=True))

def export():
 from scripts.fit_gs_quality import load_cache
 from tokengs.options import config_defaults
 verify_job_snapshot(CFG);assert read(BASE/'FIT_COMPLETE.json')['status']=='PASSED';fit=read(BASE/'FIT_COMPLETE.json');assert sha(BASE/'official_predictions.pt')==fit['official_predictions_sha256']
 rows=[r for r in load_cache(BASE) if r['part']=='official'];saved=torch.load(BASE/'official_predictions.pt',map_location='cpu',weights_only=False);assert saved['cache_sha256']==sha(BASE/'cache/export_complete.json')
 rank=int(os.environ.get('SLURM_ARRAY_TASK_ID','0'));offset=0;done=[];opt=config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=6)
 for i,r in enumerate(rows):
  size=len(r['query_ids'])
  if i%4==rank:calibrate(r,saved['predictions']['C'][offset:offset+size],ARTIFACT/'cache',ARTIFACT/'eval/Native/all',ARTIFACT/'eval',opt);done.append(r['name']);print('EXPORTED',i,r['name'],flush=True)
  offset+=size
 assert offset==len(saved['predictions']['C']);write(BASE/('EXPORT_%02d_COMPLETE.json'%rank),dict(status='PASSED',names=done,windows=len(done),backbone_loaded=False,backbone_updates=0))
if __name__=='__main__':
 if sys.argv[1] in ['smoke','cache']:cache(sys.argv[1]=='smoke')
 elif sys.argv[1]=='export':export()
 else:raise ValueError(sys.argv[1])
