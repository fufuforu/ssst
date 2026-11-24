"""Canonical per-arm runtimes; replace noncanonical A0 local cache with fresh frozen inference."""
import argparse,gc,hashlib,os,sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from stagea_gain.common import *
from stagea_gain.metrics import unproject,normals,surface,coverage,geometry,utilization,region_rows

def setup(arm):
 code=A0.parent/'model_code' if arm=='A0' else STAGE/'A2/model_code';sys.path.insert(0,str(code))
 from scripts.runtime_bootstrap import prepare_runtime
 prepare_runtime(code)
 from native_scannet.runtime import renderer
 renderer()
 from tokengs.options import config_defaults
 from tokengs.rendering.sh1 import SH1Renderer
 opt=config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=6)
 return opt,SH1Renderer(opt.evolve(znear=.015,zfar=15.))

def original_a0(opt,device):
 # Match its official exporter: original model_code and original SP installer,
 # not the later generalized-budget/numeric-head local intervention factory.
 from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted
 from tokengs.models.unified_superpoints import UnifiedQueryConfig
 from scripts.native_joint4_support import task_state
 from scripts.resilient_esam_cache import install_caches
 from sprecon.model import install
 cfg=read(SPECS['A0']['config']);saved=torch.load(SPECS['A0']['checkpoint'],map_location='cpu',mmap=True,weights_only=False)
 assert saved['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
 model=AnchorQPInstTokAdapted(opt,config=UnifiedQueryConfig(**saved['meta']['config']),scene_scale_head=False,adaptation_config=cfg).to(device);install(model,'B1')
 target=task_state(model);assert target.keys()==saved['model'].keys()
 with torch.no_grad():
  for k,v in target.items():assert v.shape==saved['model'][k].shape;v.copy_(saved['model'][k])
 del saved;model.requires_grad_(False).eval();model._anchor_smoke=False;install_caches(model,cfg['readonly_frozen_cache'])
 return model,{n:p._version for n,p in model.named_parameters()}

def replay_checks(rgb,record,arm):
 from PIL import Image
 checks=[]
 for vi,frame in enumerate(record['context']+record['novel']):
  path=SPECS[arm]['evaluation']/'all'/record['name']/'rgb'/(record['scene']+'_'+str(frame)+'.png')
  expected=np.asarray(Image.open(path).convert('RGB'),int);actual=np.floor(rgb[vi].transpose(1,2,0)*255+.5).astype(int);delta=abs(actual-expected)
  checks.append(dict(frame=frame,mean_uint8_abs=float(delta.mean()),max_uint8_abs=int(delta.max())))
 return checks

def worker(arm):
 output=RUN/'gpu';output.mkdir(exist_ok=True);spec=SPECS[arm];cases=read(RUN/'configuration.json')['cases'];rows=[];tokens=[];proofs={};checks=[];legacy=[]
 assert not (output/(arm+'_COMPLETE.json')).exists()
 torch.set_num_threads(4);device=torch.device('cuda',0);torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 opt,renderer=setup(arm)
 from scripts.train_dual_stream_v1 import build_batch
 from stagea.local_probe import contribution
 from stagea_gain.reuse import state
 official={r['name']:r for r in read(spec['evaluation']/'export_complete.json')['records']};model=None;versions=None;inferred=0
 for case in cases:
  folder=output/f"cohort{case['index']:04d}";folder.mkdir(exist_ok=True);record=case['record'];name=record['name'];room=record['scene'].split('_')[0];ref=official[name]
  if arm!='A0' and case['kind']=='reuse16':
   ev=DENSE/f"window{case['reuse_window']:02d}/DENSE_EVIDENCE.pt";e=torch.load(ev,map_location='cpu',weights_only=False)
   gt=e['all_rgb'][0].numpy();depth=e['oracle_gt_depth_m'][0,:,0].numpy();pose=e['oracle_gt_c2w_public'][0].numpy();intr=e['known_intrinsics'][0].numpy();cam=np.asarray(ref['GT_render_cam_view'],np.float32)
   path,g,anchor,_=state(case['reuse_window'],case['index'],arm);proofs[str(path)]=sha(path);scene=torch.as_tensor(g,dtype=torch.float32,device=device)[None];cache='official_saved_state'
  else:
   if model is None:
    if arm=='A0':model,versions=original_a0(opt,device)
    else:
     from stagea_gain.gpu import load_model
     model,versions=load_model(arm,opt,device)
   batch=build_batch(opt,record,device);assert batch['frame_ids'][0].cpu().tolist()==record['context']+record['novel']
   assert hashlib.sha256(batch['images_all'].float().cpu().contiguous().numpy().tobytes()).hexdigest()==ref['input_rgb_sha256']
   assert batch['cam_view_all'][0].cpu().tolist()==ref['GT_render_cam_view'] and batch['intrinsics_all'][0].cpu().tolist()==ref['GT_intrinsics']
   with torch.no_grad():pred=model.generate_unposed(batch['images_input'],batch['intrinsics_all'][:,:2])
   scene=pred['gaussians'].detach();anchor=model.core.reconstruction.anchor_seed['mu'][0].cpu().numpy();g=scene[0].cpu().numpy().astype(float)
   gt=batch['images_all'][0].cpu().numpy();depth=batch['depth_gt_m_all'][0,:,0].cpu().numpy();cam=batch['cam_view_all'][0].cpu().numpy();intr=batch['intrinsics_all'][0].cpu().numpy();pose=np.linalg.inv(cam.transpose(0,2,1));cache='fresh_original_A0' if arm=='A0' else 'fresh_frozen_inference';inferred+=1
   torch.save(dict(gaussians=scene.cpu(),anchors_internal=anchor,name=name,checkpoint=str(spec['checkpoint']),checkpoint_sha256_reference=spec['sha256'],runtime=cache),folder/(arm+'_STATE.pt'));del pred,batch
   if arm=='A0' and case['kind']=='reuse16':
    path,old,old_anchor,_=state(case['reuse_window'],case['index'],arm);legacy.append(dict(window=name,legacy_state=str(path),mean_abs_gs_difference=float(abs(old-g).mean()),mean_center_difference_m=float(np.linalg.norm(old[:,:3]-g[:,:3],axis=1).mean()/.15)))
  assert scene.shape==(1,65536,23) and anchor.shape==(spec['tokens'],3)
  camt=torch.as_tensor(cam,device=device)[None];kt=torch.as_tensor(intr,device=device)[None]
  with torch.no_grad():render=renderer.render(scene,camt,scene.new_zeros(3),kt);rgb=render['images_pred'][0].clamp(0,1).cpu().numpy();rd=render['depths_pred'][0,:,0].cpu().numpy()/.15;alpha=render['alphas_pred'][0,:,0].cpu().numpy()
  check=dict(arm=arm,window=name,runtime=cache,views=replay_checks(rgb,record,arm));checks.append(check);write(output/(arm+'_REPLAY_CHECKS.json'),checks)
  assert all(v['mean_uint8_abs']<.1 and v['max_uint8_abs']<=3 for v in check['views']),check
  assert np.isfinite(rgb).all() and np.isfinite(rd).all() and np.isfinite(alpha).all()
  np.savez_compressed(folder/(arm+'_RENDERS.npz'),rgb=rgb,depth_m=rd,alpha=alpha)
  if arm=='A0':np.savez_compressed(folder/'GT.npz',rgb=gt,depth_m=depth,c2w_public=pose,intrinsics=intr)
  else:
   refgt=np.load(folder/'GT.npz');assert np.array_equal(gt,refgt['rgb']) and np.array_equal(depth,refgt['depth_m'])
  weights=np.stack([contribution(renderer,scene,camt[:,v:v+1],kt[:,v:v+1])[0].cpu().numpy() for v in range(6)]);np.save(folder/(arm+'_PER_VIEW_GS_MASS.npy'),weights)
  gm=g.copy();gm[:,:3]/=.15;gm[:,4:7]/=.15;anchors=np.asarray(anchor,dtype=np.float64)/4/.15;points=unproject(depth,pose,intr);normal=normals(points,depth);surf,sn=surface(points,normal);ctx,cn=surface(points[:2],normal[:2]);spacing=cKDTree(anchors).query(anchors,k=7)[0][:,-1]
  metric,token,aux=geometry(gm,anchors,spacing,surf,sn,spec['children']);metric.update({'context_'+k:v for k,v in coverage(anchors,ctx).items()});np.savez_compressed(folder/(arm+'_GEOMETRY_AUX.npz'),**{k:np.asarray(v,dtype=np.float32) for k,v in aux.items()})
  for split,w in [('context',weights[:2].sum(0)),('novel',weights[2:].sum(0))]:metric.update({split+'_'+k:v for k,v in utilization(w,spec['children'],aux).items()})
  metric.update(novel_per_view_ess_fraction_mean=float(np.mean([utilization(w,spec['children'],aux)['gs_ess_fraction'] for w in weights[2:]])),novel_mean_alpha=float(alpha[2:].mean()),novel_valid_gt_mean_alpha=float(alpha[2:][depth[2:]>0].mean()) if (depth[2:]>0).any() else None,arm=arm,window=name,room=room,index=case['index'],tokens=spec['tokens'],gs=65536,surface_voxels=len(surf),surface_context_voxels=len(ctx),cache_source=cache)
  rows.append(metric);tokens.extend([dict(arm=arm,window=name,room=room,**r) for r in token]);csvwrite(output/(arm+'_GEOMETRY_AND_UTILIZATION.csv'),rows)
  write(folder/(arm+'_COMPLETE.json'),dict(status='PASSED',parameter_updates=0,replay_all6_passed=True,weights_conserved=True))
  if model is not None:
   assert all(not p.requires_grad and p.grad is None and p._version==versions[n] for n,p in model.named_parameters())
   model.core.reconstruction.anchor_seed=None;model.core.reconstruction.anchor_final=None
  del scene,render,weights,g,gm,aux;print(arm,name,'complete',flush=True)
 csvwrite(output/(arm+'_TOKEN_GEOMETRY.csv'),tokens);write(output/(arm+'_FROZEN_MODEL.json'),dict(status='PASSED',checkpoint=str(spec['checkpoint']),checkpoint_sha256_reference=spec['sha256'],parameter_updates=0,windows_newly_inferred=inferred,original_A0_runtime=arm=='A0'))
 write(output/(arm+'_LEGACY_CACHE_AUDIT.json'),legacy);write(output/(arm+'_PROVENANCE.json'),dict(reused_state_sha256=proofs,no_optimizer=True));write(output/(arm+'_COMPLETE.json'),dict(status='PASSED',records=len(rows),rooms=len({r['room'] for r in rows}),parameter_updates=0))

def merge():
 output=RUN/'gpu';cases=read(RUN/'configuration.json')['cases'];rows=[];tokens=[];checks=[]
 for arm in SPECS:
  assert read(output/(arm+'_COMPLETE.json'))['records']==48
  rows+=csvread(output/(arm+'_GEOMETRY_AND_UTILIZATION.csv'));tokens+=csvread(output/(arm+'_TOKEN_GEOMETRY.csv'));checks+=read(output/(arm+'_REPLAY_CHECKS.json'))
 assert len(rows)==144;csvwrite(output/'GEOMETRY_AND_UTILIZATION.csv',rows);csvwrite(output/'TOKEN_GEOMETRY.csv',tokens);write(output/'REPLAY_CHECKS.json',checks)
 tiles=[]
 for case in cases:
  folder=output/f"cohort{case['index']:04d}";gt=np.load(folder/'GT.npz');pred={a:np.load(folder/(a+'_RENDERS.npz')) for a in SPECS};r=case['record']
  for vi in range(2,6):tiles.extend(region_rows(gt['rgb'][vi].transpose(1,2,0),gt['depth_m'][vi],{a:(v['rgb'][vi].transpose(1,2,0),v['depth_m'][vi]) for a,v in pred.items()},r['name'],r['scene'].split('_')[0],vi,intrinsics=gt['intrinsics'][vi]))
 regions=output/'common_regions';regions.mkdir();csvwrite(regions/'REGIONS.csv',tiles)
 from stagea_gain.region_analysis import analyze
 analyze(regions);write(output/'COMPLETE.json',dict(status='READONLY_DIAGNOSTICS_COMPLETE',arms=3,windows=48,rooms=40,records=144,parameter_updates=0,repair='Original A0 runtime fresh generation, strict six-view official replay, independent arm processes'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A0','A1','A2']);p.add_argument('--merge',action='store_true');a=p.parse_args()
 if a.merge:merge()
 else:worker(a.arm)
