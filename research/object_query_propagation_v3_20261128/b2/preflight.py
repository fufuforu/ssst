"""Real ScanNet, full-width four-frame integration; quality is never a gate."""
import argparse,gc,hashlib,json,os,socket,time,traceback
from pathlib import Path
from unittest.mock import patch
import torch
from .config import Config
from .factory import build
from .data import Dataset,move_batch
from .losses import sequence_loss
from .training import parameter_groups
from .state import State

VERSION='object_query_propagation_v3'

def write(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def norm(t):
    return float(t.detach().float().square().sum().sqrt()) if t is not None else 0.


def family_norm(model,name):
    return sum(norm(p.grad)**2 for p in model.get_submodule(name).parameters())**.5


def branch_probe(model,proposal,current,k,camera):
    """Real-feature conditional branch audit, separate from natural acceptance.

    Makes one explicit persistent fixture from a real proposal, never GT or a
    changed production threshold. Tests propagation even if fresh births are zero.
    """
    module=model.understanding;old=module.empty_objects('cuda')
    q=proposal.object_queries[:,:1].detach().float().clone().requires_grad_()
    if not q.numel():return dict(status='NOT_EXERCISED',reason='real sample has no proposals')
    old.object_queries=old.object_queries.clone();old.object_queries[:,0]=q[:,0]
    old.active_mask[:,0]=True;old.object_ids[:,0]=0
    local=camera.new_tensor([[[0.,0.,1.]]])
    old.centers[:,0]=(local@camera[:,:3,:3].transpose(-1,-2)+camera[:,:3,3][:,None])[:,0]
    scene=[current.flatten(2).transpose(1,2)]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        updated=old
        for _ in range(4):
            updated,_,p=module.propagate(updated,proposal,current,scene,camera,k)
        end=updated.object_queries[:,0].float().square().mean()
    dq,dgate=torch.autograd.grad(end,(q,module.visible.weight),allow_unused=True)
    assert norm(dq)>0 and norm(dgate)>0,'Query or visibility gate gradient disconnected'
    outside=old.detach();outside.centers=outside.centers.clone()
    local=camera.new_tensor([[[0.,0.,-1.]]])
    outside.centers[:,0]=(local@camera[:,:3,:3].transpose(-1,-2)+camera[:,:3,3][:,None])[:,0]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        frozen,_,_=module.propagate(outside,proposal,current,scene,camera,k)
    torch.testing.assert_close(frozen.object_queries[:,0],outside.object_queries[:,0],rtol=0,atol=0)
    assert bool(frozen.active_mask[0,0]) and int(frozen.object_ids[0,0])==0
    return dict(status='PASSED',protocol='controlled history fixture using real proposal/current features; no GT',
                history_gradient=norm(dq),visibility_gradient=norm(dgate),four_frame_query_BPTT=True,outside_query_bitwise_preserved=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path)
    p.add_argument('--sample-indices',type=int,nargs='+',default=[0,7]);a=p.parse_args()
    root=a.root;directory=root/'preflight';directory.mkdir(exist_ok=False)
    start=time.monotonic();torch.cuda.set_device(0)
    hardware=dict(node=socket.gethostname(),gpu=torch.cuda.get_device_name(),total_bytes=torch.cuda.get_device_properties(0).total_memory)
    write(directory/'STARTED.json',dict(version=VERSION,hardware=hardware,samples=a.sample_indices))
    try:
        c=Config(**json.loads((root/'config.json').read_text()))
        assert (c.tokens_per_frame,c.children,c.max_objects)==(1024,16,100)
        model=build(c,'cuda',directory/'INITIALIZATION.json');model.train()
        assert not any(n.startswith(('understanding.affinity.','understanding.fusion.')) for n,_ in model.named_parameters())
        data=Dataset(root/'sequence_manifest.json','train',root/'data_cache',c)
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
        groups,_=parameter_groups(model,c)
        optimizer=torch.optim.AdamW(groups,lr=c.learning_rate,betas=(.9,.95),eps=1e-8)
        from torch.utils.tensorboard import SummaryWriter
        event_dir=root/'tensorboard'/('preflight_'+os.environ.get('SLURM_JOB_ID','local'))
        writer=SummaryWriter(str(event_dir))
        reports=[];all_grads={};torch.cuda.reset_peak_memory_stats()
        for iteration,index in enumerate(a.sample_indices):
            batch=move_batch(data[index],'cuda');update=101 if iteration==0 else 2000
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs,state=model(batch['inputs']['images'][None],batch['inputs']['intrinsics'][None],update)
            assert len(outputs)==4
            candidates=[o['candidate_spatial'].latent_tokens for o in outputs]
            proposals=[o['candidate_objects'].object_queries for o in outputs]
            for value in candidates+proposals:
                if value.requires_grad:value.retain_grad()
            # Test last-frame spatial graph, independently of the early-frame loss.
            temporal_spatial=torch.autograd.grad(outputs[-1]['full']['gaussians'].float().sum(),candidates[0],retain_graph=True,allow_unused=True)[0]
            assert norm(temporal_spatial)>0,'Four-frame reconstruction BPTT disconnected'
            historical=[i for i,o in enumerate(outputs[:-1]) if o['propagation']['admitted_proposals'].numel()]
            temporal_object=None
            if historical:
                temporal_object=torch.autograd.grad(outputs[-1]['full']['class_logits'].float().square().sum(),proposals[historical[0]],retain_graph=True,allow_unused=True)[0]
                assert norm(temporal_object)>0,'Four-frame inherited query BPTT disconnected'
            for value in candidates+proposals:value.grad=None
            budget=((len(data)+c.global_batch-1)//c.global_batch)*c.epochs
            loss,metrics=sequence_loss(model,outputs,batch,perceptual,update,budget,diagnostic=True)
            assert bool(torch.isfinite(loss))
            loss.backward()
            assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),'Nonfinite gradient'
            names=['decoder.blocks','decoder.color_blocks','decoder.non_rgb','decoder.color_head','recurrent',
                'camera_head','depth_adapter','understanding.object_decoder','understanding.birth','understanding.detection',
                'understanding.visible','understanding.semantic_update']
            gradients={name:family_norm(model,name) for name in names}
            for name,value in gradients.items():all_grads[name]=max(all_grads.get(name,0),value)
            rejected=[]
            for o,sp,pq in zip(outputs,candidates,proposals):
                spatial_reject=~o['accepted']
                if spatial_reject.any():
                    assert sp.grad is not None and norm(sp.grad[:,spatial_reject])>0
                accepted=o['propagation']['admitted_proposals']
                mask=torch.ones(pq.shape[1],device='cuda',dtype=torch.bool);mask[accepted]=False
                if mask.any():
                    assert pq.grad is not None and norm(pq.grad[:,mask])>0,'Rejected proposal has no learning path'
                    rejected.append(norm(pq.grad[:,mask]))
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
            probe=model.understanding.object_decoder[0].linear1.weight
            before=probe.detach().clone();optimizer.step()
            delta=norm(probe.detach()-before);assert delta>0,'Object Decoder did not update'
            report=dict(sample_index=index,metadata=batch['metadata'],update=update,loss=float(loss.detach()),gradients=gradients,
                last_to_first_spatial_gradient=norm(temporal_spatial),last_to_first_object_gradient=norm(temporal_object),
                natural_history_bptt_exercised=bool(historical),rejected_proposal_gradient_norms=rejected,optimizer_parameter_delta=delta,
                frames=[dict(tokens=o['num_tokens'],gaussians=o['num_gaussians'],objects=int(o['full']['active_mask'].sum()),
                    admitted_objects=len(o['propagation']['admitted_slots'])) for o in outputs],metrics=metrics)
            reports.append(report);write(directory/f'SAMPLE_{index}.json',report)
            for key,value in metrics.items():writer.add_scalar(key,value,iteration+1)
            for o in outputs:assert o['num_gaussians']==o['num_tokens']*16
            # Save real features needed for a controlled conditional branch test.
            fixture_proposal=next((o['candidate_objects'].detach() for o in outputs if o['candidate_objects'].object_queries.shape[1]),None)
            del loss,outputs,state,before,candidates,proposals,temporal_spatial,temporal_object,sp,pq,o
            optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
            if fixture_proposal is not None:
                encoded=model.encoder(batch['inputs']['images'][:1],batch['inputs']['intrinsics'][:1])
                branch=branch_probe(model,fixture_proposal,encoded['semantic_features'],batch['inputs']['intrinsics'][:1],torch.eye(4,device='cuda')[None])
                report['controlled_real_feature_history_audit']=branch
                write(directory/f'SAMPLE_{index}.json',report)
                del encoded,fixture_proposal,branch
            del batch
        required=['decoder.blocks','decoder.color_blocks','decoder.non_rgb','decoder.color_head','recurrent','camera_head',
                  'depth_adapter','understanding.object_decoder','understanding.birth','understanding.detection','understanding.semantic_update']
        assert all(all_grads.get(name,0)>0 for name in required),all_grads
        # Optimizer memory and real two-update moments have been tested; release
        # them before independent GT-free inference and official metric smoke.
        del optimizer,groups;gc.collect();torch.cuda.empty_cache();model.eval()
        validation=Dataset(root/'sequence_manifest.json','val',root/'data_cache',c)
        batch=move_batch(validation[0],'cuda');state=None
        with torch.no_grad(),patch('scipy.optimize.linear_sum_assignment',side_effect=AssertionError('Inference used Hungarian')):
            from .infer import step as infer_step
            for t in range(4):
                out,state=infer_step(model,batch['inputs']['images'][t:t+1],batch['inputs']['intrinsics'][t:t+1],state)
                assert len(state.objects.active_mask[0])==100
                assert not state.objects.object_queries.requires_grad
                if t==1:
                    state.save(directory/'INFERENCE_STATE.pt')
                    restored=State.load(directory/'INFERENCE_STATE.pt','cuda')
                    torch.testing.assert_close(restored.objects.object_queries,state.objects.object_queries)
                    del restored
                del out
        del state,batch;gc.collect();torch.cuda.empty_cache()
        from .evaluate import evaluate
        metric_receipt=evaluate(model,validation,perceptual,writer,2,directory/'METRICS_SMOKE.json',limit=1,prefix='val_smoke')
        for key in ('discovery_precision','discovery_recall','birth_precision','birth_recall','identity_consistency','slot_identity_consistency','visibility_gate_mean'):
            assert 0.<=metric_receipt['objects'][key]<=1.,(key,metric_receipt['objects'][key])
        writer.flush();writer.close()
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        events=EventAccumulator(str(event_dir));events.Reload();tags=events.Tags()['scalars']
        assert 'val_smoke/step1/context/psnr' in tags
        for expected in ['object/step1/discovery_precision','object/step1/duplicate_births','object/step2/history_update_norm']:
            assert expected in tags,expected
        assert any('semantic_miou' in k for k in tags) and any('panoptic_pq' in k for k in tags)
        receipt=dict(status='PASSED',version=VERSION,hardware=hardware,full_width=True,full_BPTT=True,
            optimizer_updates=len(reports),samples=reports,gradient_max=all_grads,inference_without_GT_or_Hungarian=True,
            metric_and_tensorboard_smoke='PASSED',peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            quality_gate=False,tensorboard_run=event_dir.name,formal_training_submitted=False,seconds=time.monotonic()-start)
        write(directory/'COMPLETE.json',receipt)
        print(json.dumps(dict(status='PASSED',version=VERSION,seconds=receipt['seconds'])),flush=True)
    except Exception:
        write(directory/'FAILED.json',dict(status='FAILED',version=VERSION,hardware=hardware,traceback=traceback.format_exc(),
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start))
        raise

if __name__=='__main__':main()
