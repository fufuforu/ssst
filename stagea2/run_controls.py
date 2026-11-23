"""One GPU: dense evidence capture16 + nine targeted controls on eight Tokens.

Never retrains B1 or modifies a Stage A artifact. Context2 optimization only.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from stagea.run_local import load_model,image_grad
from stagea.local_probe import capture_native,token_mask,contribution,paste_scene,mse_report
from stagea2.controls import ControlledLocal,ARMS
from stagea2.analyze import write,csvwrite,readcsv,sha
from stagea2.metrics import structure,normalized


def dense_description(points,depth,weight):
    p=points.detach().cpu().numpy()[0];d=depth.detach().cpu().numpy()[0,:,0];w=weight.detach().cpu().numpy()[0,:,0]
    dx=p[:,1:-1,2:]-p[:,1:-1,:-2];dy=p[:,2:,1:-1]-p[:,:-2,1:-1];norm=np.cross(dx,dy);length=np.linalg.norm(norm,axis=-1)
    ww=w[:,1:-1,1:-1];valid=np.isfinite(norm).all(-1)&(length>1e-10)&(ww>1e-4)
    valid&=np.isfinite(p[:,1:-1,1:-1]).all(-1)
    center_depth=d[:,1:-1,1:-1]
    for neighbor in [d[:,1:-1,2:],d[:,1:-1,:-2],d[:,2:,1:-1],d[:,:-2,1:-1]]:
        valid&=(neighbor>0)&(center_depth>0)&(np.abs(neighbor-center_depth)<.05*np.maximum(center_depth,1e-5))
    if valid.sum()<8:return dict(status='insufficient_visible_geometry',valid_pixels=int(valid.sum()))
    pp=p[:,1:-1,1:-1][valid];nn=norm[valid]/length[valid,None];weights=ww[valid]
    if len(pp)>1024:
        # Deterministic weighted quantile sample, no outcome dependence.
        ids=np.searchsorted(np.cumsum(normalized(weights)),(np.arange(1024)+.5)/1024);pp=pp[ids];nn=nn[ids];weights=np.ones(1024)
    step=np.linalg.norm(dx,axis=-1)[valid]/2
    spacing=np.full(len(pp),max(float(np.nanmedian(step)),1e-5))
    result=structure(pp,weights,nn,np.ones(len(pp)),spacing)
    discontinuity=np.zeros_like(d,bool)
    for axis in [1,2]:
        sl1=[slice(None)]*3;sl2=[slice(None)]*3;sl1[axis]=slice(1,None);sl2[axis]=slice(None,-1)
        a=d[tuple(sl1)];b=d[tuple(sl2)];edge=(abs(a-b)>.015)&(a>0)&(b>0)&np.isfinite(a)&np.isfinite(b)
        discontinuity[tuple(sl1)]|=edge;discontinuity[tuple(sl2)]|=edge
    result.update(status='measured_visible_surfaces_only',valid_pixels=int(valid.sum()),depth_edge_mass=float((w*discontinuity).sum()/max(w.sum(),1e-12)))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);a=p.parse_args();run=a.run;cfg=json.loads((run/'run_config.json').read_text());source=Path(cfg['stage_a_source'])
    assert not (run/'STARTED.json').exists(),'No overwrite/restart of partial scientific run'
    write(run/'STARTED.json',dict(time=time.time(),device=torch.cuda.get_device_name(0)))
    device=torch.device('cuda',0);torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=False
    model,opt,_=load_model(source,device)
    from scripts.train_dual_stream_v1 import build_batch
    from scripts.unposed_gt_protocol import gt_decoder
    from tokengs.models.dual_stream_initialization import unproject
    selection={r['id']:r for r in cfg['targets']};records=json.loads((source/'windows.json').read_text())['records'];dense=[];results=[];out=run/'gpu';out.mkdir(exist_ok=False)
    for wi,record in enumerate(records):
        folder=out/f'window{wi:02d}';folder.mkdir();batch=build_batch(opt,record,device);decoder=gt_decoder(batch);original=model.prepare_context_geometry;geo={}
        def save_geometry(omega,intrinsics):
            value=original(omega,intrinsics)
            for k in ['points','depth','confidence','c2w','k']:geo[k]=value[k].detach()
            return value
        model.prepare_context_geometry=save_geometry
        try:
            with torch.no_grad(),capture_native(model) as cache:pred=model.generate_unposed(batch['images_input'],batch['intrinsics_all'][:,:2])
        finally:model.prepare_context_geometry=original
        g=pred['gaussians'].detach();old=torch.load(source/'full'/f'window{wi:02d}'/'BASELINE_STATE.pt',map_location='cpu',weights_only=False)
        torch.testing.assert_close(g.cpu(),old['gaussians'],rtol=1e-4,atol=1e-5)
        native=model.core.reconstruction;seed=native.anchor_seed;features=json.loads((source/'full'/f'window{wi:02d}'/'TOKEN_FEATURES.json').read_text())['features']
        k=geo['k'];gtdepth=batch['depth_gt_m_all'];gtc2w=torch.linalg.inv(decoder.cam_view.transpose(-1,-2));gtpoints=unproject(gtdepth[:,:2]*.15,k,gtc2w[:,:2]);predcam=torch.linalg.inv(geo['c2w']).transpose(-1,-2)
        predmass=contribution(model.metric_gs,g,predcam,decoder.intrinsics[:,:2])[0].reshape(1024,64)
        predtexture=contribution(model.metric_gs,g,predcam,decoder.intrinsics[:,:2],image_grad(batch['images_input']))[0].reshape(1024,64)
        torch.save(dict(predicted_geometry={k:v.cpu() for k,v in geo.items()},oracle_gt_depth_m=gtdepth.cpu(),oracle_gt_c2w_public=gtc2w.cpu(),known_intrinsics=decoder.intrinsics.cpu(),context_rgb=batch['images_input'].cpu(),all_rgb=batch['images_all'].cpu()),folder/'DENSE_EVIDENCE.pt')
        for f in features:
            if not f['selected_labels']:continue
            token=f['token_id'];identifier=f'window{wi:02d}/token{token:04d}'
            with torch.no_grad():
                mask,weight=token_mask(model.metric_gs,g,token,decoder.cam_view,decoder.intrinsics)
                pmask,pweight=token_mask(model.metric_gs,g,token,predcam,decoder.intrinsics[:,:2])
            pd=dense_description(geo['points'],geo['depth'],pweight)
            ow=weight[:,:2]*(gtdepth[:,:2]>0);od=dense_description(gtpoints,gtdepth[:,:2]*.15,ow)
            dr=dict(id=identifier,room=record['scene'].split('_')[0],**{'pred_'+k:v for k,v in pd.items()},**{'oracle_'+k:v for k,v in od.items()},context_nonempty_views=int((mask[:,:2].flatten(2).sum(-1)>0).sum()),novel_nonempty_views=int((mask[:,2:].flatten(2).sum(-1)>0).sum()),relaxed_evaluable=bool(mask[:,:2].any() and mask[:,2:].any()))
            dr.update(pred_context_mass=float(predmass[token].sum()),pred_effective_gs=int((predmass[token]>1e-4).sum()),pred_context_texture=float(predtexture[token].sum()/predmass[token].sum().clamp_min(1e-8)))
            dense.append(dr);csvwrite(run/'DENSE_METRICS_112.csv',dense)
            if identifier not in selection:continue
            assert all(int(v)>0 for v in mask.flatten(2).sum(-1)[0]),'Control cohort must preserve original mask eligibility'
            targetdir=folder/f'token{token:04d}';targetdir.mkdir();torch.save(dict(mask=mask.cpu(),weight=weight.cpu()),targetdir/'MASK.pt')
            qg=cache['geometry_tokens'][0,token:token+1];qa=cache['appearance_tokens'][0,token:token+1];mu=seed['mu'][0,token:token+1];radius=seed['radius'][0,token:token+1]
            gt=batch['images_all'];cam=decoder.cam_view;intr=decoder.intrinsics
            def render(scene,views=6):return model.metric_gs.render(scene,cam[:,:views],scene.new_zeros(3),intr[:,:views])['images_pred'].clamp(0,1)
            with torch.no_grad():baseimage=render(g)
            nn=torch.cdist(g[0,token*64:(token+1)*64,:3],geo['points'].reshape(-1,3).nan_to_num(nan=1e6)).argmin(-1)
            targets=geo['points'].reshape(-1,3)[nn];layout=(targets-g[0,token*64:(token+1)*64,:3])*4*.25
            for arm,options in ARMS.items():
                kwargs=dict(options)
                if arm=='R64':kwargs['reallocate']=layout
                local=ControlledLocal(native,qg,qa,mu,radius,**kwargs)
                if options['count']==96:
                    # Tiny fixed antithetic displacement breaks exact duplicate
                    # symmetry. Composited footprint is not exactly preserved.
                    gen=torch.Generator().manual_seed(20261123);jitter=torch.randn(32,3,generator=gen).to(device)*radius.item()*.001
                    local.layout[:32]=jitter;local.layout[64:]=-jitter
                params=[v for v in local.parameters() if v.requires_grad];count=sum(v.numel() for v in params)
                assert count==(5568 if options['latent']!='none' else 1472 if arm!='G96_full' else 2208)
                optimizer=torch.optim.Adam(params,lr=.01);trajectory=[];start=time.monotonic()
                with torch.no_grad():
                    if options['count']==64 and arm!='R64':torch.testing.assert_close(local(),g[0,token*64:(token+1)*64],rtol=1e-4,atol=1e-5)
                for step in range(65):
                    if step in [0,16,64]:
                        with torch.no_grad():
                            localg=local();scene,_=paste_scene(g,localg,token);image=render(scene);m=mse_report(image,gt,mask)
                            np.savez_compressed(targetdir/f'{arm}_step{step:02d}.npz',rgb=image[0,2:].cpu().numpy().astype('float16'),local_gaussians=localg.cpu().numpy())
                            mass=contribution(model.metric_gs,scene,cam[:,:2],intr[:,:2])[0][-len(localg):];np.save(targetdir/f'{arm}_step{step:02d}_CONTRIBUTION.npy',mass.cpu().numpy())
                            results.append(dict(id=identifier,room=dr['room'],arm=arm,step=step,parameters=count,local_gaussians=len(localg),**m,context_mass=float(mass.sum()),new32_mass=float(mass[64:].sum()) if len(mass)==96 else 0.,elapsed_seconds=time.monotonic()-start))
                            csvwrite(run/'CONTROL_RESULTS.csv',results)
                    if step==64:break
                    optimizer.zero_grad(set_to_none=True);scene,_=paste_scene(g,local(),token);image=render(scene,2)
                    loss=(((image-gt[:,:2]).square().mean(2))*mask[:,:2]).sum()/mask[:,:2].sum();assert torch.isfinite(loss)
                    loss.backward()
                    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in params),'Fail closed on nonfinite/missing gradient'
                    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step();trajectory.append(dict(step=step+1,context_mse=float(loss.detach())))
                write(targetdir/f'{arm}_TRAJECTORY.json',trajectory)
                torch.save({k:v.detach().cpu() for k,v in local.named_parameters() if v.requires_grad},targetdir/f'{arm}_ENDPOINT.pt')
                del optimizer,local
        del pred,cache,batch,g,geo
    assert len(dense)==112 and len(results)==8*len(ARMS)*3
    write(run/'GPU_COMPLETE.json',dict(status='PASSED',dense_candidates=len(dense),control_tokens=8,rooms=8,steps=[0,16,64],rows=len(results),interpretation='Copied final descriptors; equal scalar budget, different latent/residual spans; no independent feature reaggregation claim'))
    from stagea2.summarize_controls import summarize
    summarize(run)
if __name__=='__main__':main()
