"""Two real optimizer updates of the selected native-A2/no-admission version."""
import gc,json,os,time,datetime,hashlib,traceback
import torch
import torch.distributed as dist
from torch import nn
from .native import ROOT,load_a2,LiveReconstruction,scale_gs
from .train import load_blob,device_tree,write


class Joint(nn.Module):
    def __init__(self,reconstruction,query):super().__init__();self.reconstruction=reconstruction;self.query=query
    def forward(self,frames,state=None):return self.query(frames,self.reconstruction,state)
    def step(self,frame,state=None):
        outputs,state=self.forward([frame],state);return outputs[0],state


def samples(model):
    value=torch.cat([torch.cat((p.detach().flatten()[:8],p.detach().flatten()[-8:])).float() for p in model.parameters() if p.requires_grad]).cpu()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest(),value


def reconstruction_loss(outputs,blob,renderer,perceptual,phase):
    from native_scannet.core import ssim_loss,visibility,chamfer,schedule
    from scripts.instok_numeric_stability import supported_chamfer_cloud
    from b2.data import scopes
    from torch.nn.functional import l1_loss,relu
    from torch.utils.checkpoint import checkpoint
    import math
    truth=blob['supervision'];weights=schedule(phase,4172);terms=[];psnr=[];measurements={}
    def record(render,target,v,prefix,ssim_value=None,lp_value=None):
        image=render['images_pred'].clamp(0,1)
        with torch.no_grad():
            mse=(image-target).square().mean();ssim=ssim_loss(image.flatten(0,1),target.flatten(0,1)) if ssim_value is None else ssim_value.detach()
            lp=perceptual(image.flatten(0,1).float()*2-1,target.flatten(0,1).float()*2-1).mean() if lp_value is None else lp_value.detach()
            values=dict(psnr=-10*mse.clamp_min(1e-12).log10(),ssim=1-2*ssim,lpips=lp)
            depth=render['depths_pred']/.15;gt=truth['depth_m'][v:v+1][None];valid=(gt>0)&torch.isfinite(depth)
            if valid.any():values.update(depth_absrel=((depth[valid]-gt[valid]).abs()/gt[valid]).mean(),depth_rmse=(depth[valid]-gt[valid]).square().mean().sqrt())
            values=dict(zip(values,torch.stack(list(values.values())).float().cpu().tolist()))
        for key,value in values.items():measurements.setdefault(prefix+'_'+key,[]).append(value)
        return values
    for t,out in enumerate(outputs):
        gs=out['full']['gaussians'];scope=scopes(t,truth['novel_eligible']);views=[v for group in scope.values() for v in group];values=[]
        for name,v in [(name,v) for name,group in scope.items() for v in group]:
            cam=torch.linalg.inv(truth['c2w'][v:v+1][None]).transpose(-1,-2);k=truth['intrinsics'][v:v+1][None]
            def rgb(g,pose,intr):return renderer.render(g,pose,g.new_zeros(3),intr)
            rendered=checkpoint(rgb,gs,cam,k,use_reentrant=False);image=rendered['images_pred'].clamp(0,1);target=truth['rgb'][v:v+1][None]
            ssim_term=ssim_loss(image.flatten(0,1),target.flatten(0,1));lp=None
            value=l1_loss(image,target)+.2*ssim_term
            if weights['lpips']:
                lp=checkpoint(lambda a,b:perceptual(a,b).mean(),image.flatten(0,1).float()*2-1,target.flatten(0,1).float()*2-1,use_reentrant=False)
                value=value+weights['lpips']*lp
            values.append(value)
            scalar=record(rendered,target,v,f'train/step{t+1}/recon/{name}',ssim_term,lp)
            if t==0:
                for key,value0 in scalar.items():measurements['train/step1/recon/solo_'+key]=[value0]
            if v==t:psnr.append(scalar['psnr'])
        view=torch.linalg.inv(truth['c2w'][views][None]).transpose(-1,-2)
        term=torch.stack(values).mean()+visibility(gs[0,:,:3],dict(cam_view=view,intrinsics=truth['intrinsics'][views][None]),near=.015)
        if weights['opacity']:term=term+weights['opacity']*relu(math.log(.1)-gs[...,3].clamp_min(1e-8).log()).mean()
        if weights['chamfer']:
            points=torch.stack([f['pointmap'] for f in blob['frames'][:t+1]],1)
            confidence=torch.stack([f['native_observation']['seed_input']['omega']['confidence'][:,0] for f in blob['frames'][:t+1]],1)
            cloud=supported_chamfer_cloud(points,confidence)
            term=term+weights['chamfer']*chamfer(gs[0,:,:3]*4,cloud)
        terms.append(term)
        if t:
            with torch.no_grad():
                solo=out['solo']['gaussians'];cam=torch.linalg.inv(truth['c2w'][t:t+1][None]).transpose(-1,-2);k=truth['intrinsics'][t:t+1][None]
                rendered=renderer.render(solo,cam,solo.new_zeros(3),k)
                record(rendered,truth['rgb'][t:t+1][None],t,f'train/step{t+1}/recon/solo')
    logs={k:sum(v)/len(v) for k,v in measurements.items()}
    for t in range(len(outputs)):
        for key in ['psnr','ssim','lpips']:
            current=logs[f'train/step{t+1}/recon/current_{key}'];history=logs.get(f'train/step{t+1}/recon/history_{key}',0.)
            logs[f'train/step{t+1}/recon/context_{key}']=(current+t*history)/(t+1)
    for scope in ['context','current','history','novel','solo']:
        for metric in ['psnr','ssim','lpips','depth_absrel','depth_rmse']:
            values=[v for k,v in logs.items() if k.endswith('/'+scope+'_'+metric)]
            if values:logs[f'train/recon/{scope}_{metric}']=sum(values)/len(values)
    return torch.stack(terms).mean(),dict(current_psnr=psnr,lpips_weight=weights['lpips'],chamfer_weight=weights['chamfer'],metrics=logs)


def run():
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(rank);torch.set_num_threads(4)
    selection=json.loads((ROOT/'reports/SELECTION.json').read_text());variant=selection['candidate']
    out=ROOT/'joint_preflight';out.mkdir(exist_ok=True);start=time.monotonic()
    try:
        dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30))
        # Install the pinned A2 runtime before importing understanding modules.
        baseline,identity=load_a2()
        from .model import QueryModel,FeatureRenderer,make_config,screen_loss
        from b2.training import average_gradients,aggregate_scalars,family_gradient_norms
        reconstruction=LiveReconstruction(baseline,variant)
        baseline.core.reconstruction.requires_grad_(True).train()
        c=make_config(ROOT,variant);c.global_batch=8;torch.manual_seed(42)
        query=QueryModel(c,variant,FeatureRenderer(baseline.metric_gs)).cuda().train()
        checkpoint=torch.load(selection['checkpoint'],map_location='cpu',weights_only=False)
        query.understanding.load_state_dict(checkpoint['understanding'],strict=True)
        model=Joint(reconstruction,query)
        del baseline,checkpoint;gc.collect();torch.cuda.empty_cache()
        groups=[]
        for family,module,lr in [('reconstruction',model.reconstruction.decoder,1e-5),('understanding',model.query.understanding,1e-4)]:
            for decay in [0.,.05]:
                parameters=[p for p in module.parameters() if p.requires_grad and (.05 if p.ndim>=2 else 0.)==decay]
                if parameters:groups.append(dict(params=parameters,lr=lr,weight_decay=decay,family=family))
        parameters=[p for p in model.parameters() if p.requires_grad]
        assert sum(len(g['params']) for g in groups)==len(parameters)
        from torch.distributed.optim import ZeroRedundancyOptimizer
        optimizer=ZeroRedundancyOptimizer(groups,optimizer_class=torch.optim.AdamW,betas=(.9,.95),eps=1e-8,foreach=False)
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
        writer=None
        if rank==0:
            from torch.utils.tensorboard import SummaryWriter
            writer=SummaryWriter(str(ROOT/'tensorboard'/f'joint_{variant}'),flush_secs=15)
        # Exact native-A2 first-frame witness BEFORE any update. Compare both
        # the source forward_decoder and the restored scene wrapper.
        blob=device_tree(load_blob(ROOT/'cache'/f'train_{rank:03d}.pt',raw=True))
        obs=blob['frames'][0]['native_observation'];n=model.reconstruction.decoder.native
        from native_scannet.core import model_input
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            n.vggt_encoder.row=obs['row'];latent=n.forward_encoder(model_input(obs['row']).encoder);n.vggt_encoder.row=None
            n.anchor_seed=obs['seed'];original=scale_gs(n.forward_decoder(latent).float())
            restored,_,_=model.reconstruction.decoder(latent,obs['seed'])
            torch.testing.assert_close(restored,original,rtol=1e-4,atol=1e-5)
        del blob,original,restored,latent
        # Independent raw BF16 executions are not bit-reproducible: see88408.
        # Verify temporal/API logic at identical predicted observations instead.
        # Inputs, order and counts are checked EXACTLY, tolerances are unchanged.
        from .parity_fixture import SharedObservations
        from streaming_v1.rendering import A2Renderer
        control=device_tree(load_blob(ROOT/'cache'/f'train_{rank:03d}.pt',raw=True))
        targets=[('native_sp',n.sp_initializer,'forward',False),
            ('current_feature_lift',A2Renderer,'lift',True)]
        if hasattr(model.query.understanding,'query_initializer'):
            targets.append(('object_sp',model.query.understanding.query_initializer,'forward',False))
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            digest_before,_=samples(model)
            with SharedObservations(targets) as fixture:
                expected,_=model(control['frames'])
                saved=[{k:o['full'][k].cpu().clone() for k in ['gaussians','membership','object_ids','active_mask','p_class']} for o in expected]
                del expected
                fixture.replay();state=None
                for frame,reference in zip(control['frames'],saved):
                    actual,state=model.step(frame,state)
                    for key,tensor in reference.items():
                        value=actual['full'][key].cpu()
                        if value.is_floating_point():torch.testing.assert_close(value,tensor,rtol=1e-4,atol=1e-5,msg=key)
                        else:assert torch.equal(value,tensor),key
                parity=fixture.report()
                assert 'gs_parts' not in state and 'decoded_parts' not in state
            digest_after,_=samples(model);assert digest_after==digest_before
        write(out/f'INFERENCE_PARITY_rank{rank}.json',dict(status='PASSED',
            method='shared predicted observations; exact input values/call order; real temporal decoders rerun',
            original_tolerance=dict(rtol=1e-4,atol=1e-5),raw_BF16_parity_certified=False,
            raw_BF16_diagnostic_job=88408,**parity))
        del control,saved,state,actual,fixture,targets
        gc.collect();torch.cuda.empty_cache()
        reports=[]
        for iteration,phase in enumerate([101,2200]):
            optimizer.zero_grad(set_to_none=True)
            blob=device_tree(load_blob(ROOT/'cache'/f'train_{rank+iteration*8:03d}.pt',raw=True))
            digest,before=samples(model);hashes=[None]*world;dist.all_gather_object(hashes,digest);assert len(set(hashes))==1
            torch.cuda.reset_peak_memory_stats();tick=time.monotonic()
            with torch.autocast('cuda',dtype=torch.bfloat16):outputs,state=model(blob['frames'])
            assert [o['num_gaussians'] for o in outputs]==[16384,32768,49152,65536]
            assert state['spatial'].token_ids.unique().numel()==4096
            witness=torch.autograd.grad(outputs[-1]['full']['gaussians'].square().mean(),outputs[0]['reconstruction_tokens'],retain_graph=True)[0]
            assert torch.isfinite(witness).all() and float(witness.abs().sum())>0,'Native2048 four-frame BPTT disconnected'
            rec_loss,rec_metrics=reconstruction_loss(outputs,blob,model.reconstruction.renderer,perceptual,phase)
            query_loss,metrics=screen_loss(query,outputs,blob,127,128)
            loss=rec_loss+query_loss
            assert torch.isfinite(loss);loss.backward()
            families=['reconstruction.decoder.native.'+name for name in ['enc_dec_backbone.decoder_blocks','post_rgb_decoder_blocks',
                'patch_embed','patch_plucker_embed','vggt_encoder.eye_layer_mlp','sp_initializer']]
            branch_gradients=family_gradient_norms(model,families)
            assert all(value>0 for value in branch_gradients.values()),branch_gradients
            average_gradients(parameters,world)
            from scripts.instok_numeric_stability import clip_independent_branches
            grad=clip_independent_branches(optimizer)
            assert all(value>0 for value in grad.values()),grad
            optimizer.step();torch.cuda.synchronize()
            digest,after=samples(model);hashes=[None]*world;dist.all_gather_object(hashes,digest);assert len(set(hashes))==1
            delta=float((after-before).abs().max());assert delta>0
            logs=dict(metrics,**rec_metrics['metrics']);logs.update({'loss/reconstruction':float(rec_loss),'loss/joint_total':float(loss),
                'optim/reconstruction_grad_norm':grad['reconstruction'],'optim/understanding_grad_norm':grad['understanding']})
            pooled=aggregate_scalars({k:[v] for k,v in logs.items()},torch.device('cuda',rank),world)
            if writer:
                for key,value in pooled.items():writer.add_scalar(key,value,iteration+1)
            reports.append(dict(iteration=iteration+1,phase=phase,loss=float(loss),reconstruction_loss=float(rec_loss),
                understanding_loss=float(query_loss),gradient_norms=grad,parameter_sample_delta=delta,
                native_branch_gradients=branch_gradients,
                first_frame_BPTT_gradient_norm=float(witness.norm()),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-tick,
                prefix_gaussians=[o['num_gaussians'] for o in outputs],admission_acceptance=1.,**rec_metrics))
            write(out/f'rank{rank}_update{iteration+1}.json',reports[-1])
            del outputs,state,loss,rec_loss,query_loss,blob,witness,before,after
        write(out/f'COMPLETE_rank{rank}.json',dict(status='PASSED',rank=rank,variant=variant,updates=2,
            native_first_frame_parity=True,updates_detail=reports,A2=identity,seconds=time.monotonic()-start))
        dist.barrier()
        if rank==0:
            receipts=[json.loads((out/f'COMPLETE_rank{i}.json').read_text()) for i in range(world)]
            write(out/'COMPLETE.json',dict(status='PASSED',variant=variant,world_size=8,optimizer_updates=2,
                native_first_frame_parity=True,full_BPTT_frames=4,admission=False,
                streaming_step_sequence_parity_with_shared_observations=True,raw_BF16_bitwise_parity_certified=False,
                observed_numeric_nondeterminism_diagnostic_job=88408,latent_only_scene_state=True,
                max_peak_allocated_bytes=max(r['peak_allocated_bytes'] for a in receipts for r in a['updates_detail']),
                parameter_sample_parity=True,formal_training_submitted=False,ranks=receipts))
        if writer:writer.close()
        dist.destroy_process_group()
    except Exception:
        write(out/f'FAILED_rank{rank}.json',dict(status='FAILED',traceback=traceback.format_exc()));raise


if __name__=='__main__':run()
