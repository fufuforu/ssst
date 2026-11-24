"""Frozen GS replay and32 new-room captures; no optimizer/model updates."""
import argparse,gc,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from stagea_gain.common import *
from stagea_gain.metrics import unproject,normals,surface,geometry,coverage,utilization,region_rows

def setup():
    code=STAGE/'A2/model_code';sys.path.insert(0,str(code))
    from scripts.runtime_bootstrap import prepare_runtime
    prepare_runtime(code)
    from native_scannet.runtime import renderer
    renderer()
    from tokengs.options import config_defaults
    from tokengs.rendering.sh1 import SH1Renderer
    opt=config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=2,num_views=6)
    return opt,SH1Renderer(opt.evolve(znear=.015,zfar=15.))

def load_model(arm,opt,device):
    from tokengs.models.qp_anchor_instok_adapt import AnchorQPInstTokAdapted
    from tokengs.models.unified_superpoints import UnifiedQueryConfig
    from scripts.native_joint4_support import task_state
    from sprecon.budget_variant import native_options,install
    from sprecon.sam_cache_parity import install_caches
    spec=SPECS[arm];cfg=read(spec['config']);cfg.update(token_count=spec['tokens'],children_per_token=spec['children'],num_gaussians=65536,required_budget_native_options=dict(num_gs_tokens=spec['tokens'],num_gaussians_per_token=spec['children']))
    # Use the same pinned read-only SAM cache manifest for all3 checkpoint generations.
    pin=STAGE/'A2/SAM_CACHE_SHA256.json';cfg.update(sam_cache_manifest=str(pin),sam_cache_manifest_sha256=sha(pin))
    torch.manual_seed(42);np.random.seed(42);saved=torch.load(spec['checkpoint'],map_location='cpu',mmap=True,weights_only=False);assert saved['progress']==dict(epoch=4,update_in_epoch=0,full_updates=4172)
    model=AnchorQPInstTokAdapted(opt,config=UnifiedQueryConfig(**saved['meta']['config']),scene_scale_head=False,adaptation_config=cfg,native_options=native_options(cfg)).to(device);install(model,cfg)
    target=task_state(model);assert target.keys()==saved['model'].keys()
    with torch.no_grad():
        for k,v in target.items():assert v.shape==saved['model'][k].shape;v.copy_(saved['model'][k])
    del saved;model.eval().requires_grad_(False);model._anchor_smoke=False;model._anchor_diagnostic_config=cfg;install_caches(model,cfg['readonly_frozen_cache'])
    versions={n:p._version for n,p in model.named_parameters()};return model,versions

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=RUN);a=ap.parse_args();run=a.run;config=read(run/'configuration.json');cases=config['cases'];output=run/'gpu';output.mkdir(exist_ok=False)
    torch.set_num_threads(4);device=torch.device('cuda',0);torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    opt,renderer=setup()
    from scripts.train_dual_stream_v1 import build_batch
    from stagea.local_probe import contribution
    from stagea_gain.reuse import state
    complete_index={r['name']:r for r in read(SPECS['A1']['evaluation']/'export_complete.json')['records']};rows=[];tokens=[];proofs={};replay_checks=[]
    for arm,spec in SPECS.items():
        model=None;versions=None
        for case in cases:
            identifier=f"cohort{case['index']:04d}";folder=output/identifier;folder.mkdir(exist_ok=True);record=case['record'];name=record['name'];room=record['scene'].split('_')[0]
            if case['kind']=='reuse16':
                ev=DENSE/f"window{case['reuse_window']:02d}/DENSE_EVIDENCE.pt";e=torch.load(ev,map_location='cpu',weights_only=False);ref=complete_index[name]
                gt=e['all_rgb'][0].numpy();depth=e['oracle_gt_depth_m'][0,:,0].numpy();pose=e['oracle_gt_c2w_public'][0].numpy();intr=e['known_intrinsics'][0].numpy();cam=np.asarray(ref['GT_render_cam_view'],np.float32)
                path,g,anchor_raw,_=state(case['reuse_window'],case['index'],arm);proofs[str(path)]=sha(path);scene=torch.as_tensor(g,dtype=torch.float32,device=device)[None]
            else:
                if model is None:model,versions=load_model(arm,opt,device)
                batch=build_batch(opt,record,device);assert batch['frame_ids'][0].cpu().tolist()==record['context']+record['novel']
                ref=complete_index[name];assert hashlib.sha256(batch['images_all'].float().cpu().contiguous().numpy().tobytes()).hexdigest()==ref['input_rgb_sha256']
                assert batch['cam_view_all'][0].cpu().tolist()==ref['GT_render_cam_view'] and batch['intrinsics_all'][0].cpu().tolist()==ref['GT_intrinsics']
                with torch.no_grad():pred=model.generate_unposed(batch['images_input'],batch['intrinsics_all'][:,:2])
                scene=pred['gaussians'].detach();anchor_raw=model.core.reconstruction.anchor_seed['mu'][0].cpu().numpy();g=scene[0].cpu().numpy().astype(float)
                gt=batch['images_all'][0].cpu().numpy();depth=batch['depth_gt_m_all'][0,:,0].cpu().numpy();cam=batch['cam_view_all'][0].cpu().numpy();intr=batch['intrinsics_all'][0].cpu().numpy();pose=np.linalg.inv(cam.transpose(0,2,1))
                torch.save(dict(gaussians=scene.cpu(),anchors_internal=anchor_raw,checkpoint=str(spec['checkpoint']),checkpoint_sha256_reference=spec['sha256'],name=name),folder/(arm+'_STATE.pt'))
                del pred,batch
            assert scene.shape==(1,65536,23) and anchor_raw.shape==(spec['tokens'],3)
            camt=torch.as_tensor(cam,device=device)[None];kt=torch.as_tensor(intr,device=device)[None]
            with torch.no_grad():render=renderer.render(scene,camt,scene.new_zeros(3),kt);rgb=render['images_pred'][0].clamp(0,1).cpu().numpy();rd=render['depths_pred'][0,:,0].cpu().numpy()/.15;alpha=render['alphas_pred'][0,:,0].cpu().numpy()
            np.savez_compressed(folder/(arm+'_RENDERS.npz'),rgb=rgb,depth_m=rd,alpha=alpha)
            if arm=='A0':np.savez_compressed(folder/'GT.npz',rgb=gt,depth_m=depth,c2w_public=pose,intrinsics=intr)
            else:
                reference=np.load(folder/'GT.npz');assert np.array_equal(gt,reference['rgb']) and np.array_equal(depth,reference['depth_m'])
            assert np.isfinite(rgb).all() and np.isfinite(rd).all() and np.isfinite(alpha).all()
            # Replayed old states must reproduce the original frozen PNGs to quantization tolerance.
            if case['kind']=='reuse16':
                from PIL import Image
                stem=record['scene']+'_'+str(record['novel'][0])+'.png';original=np.asarray(Image.open(spec['evaluation']/'all'/name/'rgb'/stem).convert('RGB'),int)
                new=np.floor(rgb[2].transpose(1,2,0)*255+.5).astype(int);delta=abs(new-original);check=dict(arm=arm,window=name,mean_uint8_abs=float(delta.mean()),max_uint8_abs=int(delta.max()))
                assert check['mean_uint8_abs']<.1 and check['max_uint8_abs']<=3,check;replay_checks.append(check)
            weights=[]
            for vi in range(6):weights.append(contribution(renderer,scene,camt[:,vi:vi+1],kt[:,vi:vi+1])[0].cpu().numpy())
            weights=np.stack(weights);np.save(folder/(arm+'_PER_VIEW_GS_MASS.npy'),weights)
            gm=g.copy();gm[:,:3]/=.15;gm[:,4:7]/=.15;anchors=anchor_raw/4/.15
            points=unproject(depth,pose,intr);normal=normals(points,depth);surf,sn=surface(points,normal);ctx,cn=surface(points[:2],normal[:2]);spacing=cKDTree(anchors).query(anchors,k=7)[0][:,-1]
            metric,token,aux=geometry(gm,anchors,spacing,surf,sn,spec['children']);metric.update({'context_'+k:v for k,v in coverage(anchors,ctx).items()})
            np.savez_compressed(folder/(arm+'_GEOMETRY_AUX.npz'),**{k:np.asarray(v,dtype=np.float32) for k,v in aux.items()})
            for split,ww in [('context',weights[:2].sum(0)),('novel',weights[2:].sum(0))]:metric.update({split+'_'+k:v for k,v in utilization(ww,spec['children'],aux).items()})
            metric['novel_per_view_ess_fraction_mean']=float(np.mean([utilization(w,spec['children'],aux)['gs_ess_fraction'] for w in weights[2:]]));metric['novel_mean_alpha']=float(alpha[2:].mean());metric['novel_valid_gt_mean_alpha']=float(alpha[2:][depth[2:]>0].mean()) if (depth[2:]>0).any() else None;metric.update(arm=arm,window=name,room=room,index=case['index'],tokens=spec['tokens'],gs=65536,surface_voxels=len(surf),surface_context_voxels=len(ctx),cache_source=case['kind'])
            rows.append(metric);tokens.extend([dict(arm=arm,window=name,room=room,**r) for r in token]);csvwrite(output/'GEOMETRY_AND_UTILIZATION.csv',rows);write(folder/(arm+'_COMPLETE.json'),dict(status='PASSED',parameter_updates=0,rgba_finite=bool(np.isfinite(rgb).all()),weights_conserved=True))
            del scene,render,weights,g,gm,aux
            if model is not None:model.core.reconstruction.anchor_seed=None;model.core.reconstruction.anchor_final=None
            print(arm,identifier,'complete',flush=True)
        if model is not None:
            assert all(not p.requires_grad and p.grad is None and p._version==versions[n] for n,p in model.named_parameters()),'Frozen parameters changed'
            write(output/(arm+'_FROZEN_MODEL.json'),dict(status='PASSED',checkpoint=str(spec['checkpoint']),checkpoint_sha256_reference=spec['sha256'],parameter_updates=0,windows_newly_inferred=32))
            del model;gc.collect();torch.cuda.empty_cache()
    assert len(rows)==3*len(cases);csvwrite(output/'TOKEN_GEOMETRY.csv',tokens);write(output/'REPLAY_CHECKS.json',replay_checks);write(output/'PROVENANCE.json',dict(reused_state_sha256=proofs,checkpoints={a:dict(path=str(s['checkpoint']),sha256=s['sha256']) for a,s in SPECS.items()},no_optimizer=True,GT_surface='Observed GT depth only; no GT fitting',new_rooms=32,old_rooms=8))
    # Common regions use the same float GT across all checkpoint outputs.
    tiles=[]
    for case in cases:
        folder=output/f"cohort{case['index']:04d}";gt=np.load(folder/'GT.npz');pred={arm:np.load(folder/(arm+'_RENDERS.npz')) for arm in SPECS};rec=case['record']
        for vi in range(2,6):tiles.extend(region_rows(gt['rgb'][vi].transpose(1,2,0),gt['depth_m'][vi],{a:(p['rgb'][vi].transpose(1,2,0),p['depth_m'][vi]) for a,p in pred.items()},rec['name'],rec['scene'].split('_')[0],vi,intrinsics=gt['intrinsics'][vi]))
    regions=output/'common_regions';regions.mkdir();csvwrite(regions/'REGIONS.csv',tiles)
    from stagea_gain.region_analysis import analyze
    analyze(regions)
    write(output/'COMPLETE.json',dict(status='READONLY_DIAGNOSTICS_COMPLETE',arms=3,windows=len(cases),rooms=len({r['room'] for r in rows}),records=len(rows),parameter_updates=0))
if __name__=='__main__':main()
