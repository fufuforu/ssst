"""Real-data validation for learned fixed slots and parent-shared GS membership."""
import argparse,gc,json,os,socket,time,traceback
from pathlib import Path
from unittest.mock import patch
import torch
from .config import Config
from .factory import build
from .data import Dataset,move_batch
from .losses import sequence_loss
from .training import parameter_groups
from .state import State

VERSION='object_query_learned_slots_v4'


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def norm(t):
    return float(t.detach().float().norm()) if t is not None else 0.


def family_norm(model,name):
    return sum(norm(p.grad)**2 for p in model.get_submodule(name).parameters())**.5


def membership_check(pred,c):
    probability=pred['token_membership'];children=pred['membership'].reshape(1,-1,c.children,c.max_objects+2)
    torch.testing.assert_close(probability.sum(-1),torch.ones_like(probability[...,0]),rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(children,probability[:,:,None].expand_as(children),rtol=0,atol=0)
    assert pred['class_logits'].shape==(1,c.max_objects,19)
    assert torch.equal(pred['object_ids'],torch.arange(c.max_objects,device='cuda')[None])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True,type=Path);a=parser.parse_args()
    root=a.root;out=root/'preflight';out.mkdir(exist_ok=False);torch.cuda.set_device(0);start=time.monotonic()
    hardware=dict(node=socket.gethostname(),gpu=torch.cuda.get_device_name(),total_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    write(out/'STARTED.json',dict(version=VERSION,hardware=hardware))
    try:
        c=Config(**json.loads((root/'config.json').read_text()));assert (c.tokens_per_frame,c.children,c.max_objects)==(1024,16,100)
        model=build(c,'cuda',out/'INITIALIZATION.json');model.train()
        assert model.understanding.initial.shape==(1,100,c.semantic_dim)
        assert not any(n.startswith(('understanding.affinity.','understanding.proposal.','understanding.birth.','understanding.child_mlp.')) for n,_ in model.named_parameters())
        data=Dataset(root/'sequence_manifest.json','train',root/'data_cache',c)
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
        groups,_=parameter_groups(model,c);optimizer=torch.optim.AdamW(groups,lr=c.learning_rate,betas=(.9,.95),eps=1e-8,foreach=False)
        from torch.utils.tensorboard import SummaryWriter
        event_dir=root/'tensorboard'/('preflight_'+os.environ.get('SLURM_JOB_ID','local'));writer=SummaryWriter(str(event_dir))
        reports=[];all_gradients={};torch.cuda.reset_peak_memory_stats()
        for iteration,(index,update) in enumerate([(0,101),(7,2000)]):
            optimizer.zero_grad(set_to_none=True);batch=move_batch(data[index],'cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs,state=model(batch['inputs']['images'][None],batch['inputs']['intrinsics'][None],update)
            assert len(outputs)==4
            for o in outputs:
                membership_check(o['full'],c);membership_check(o['solo'],c)
            first=outputs[0]['slot_objects'].object_queries
            dq,di=torch.autograd.grad(outputs[-1]['full']['class_logits'].float().square().sum(),
                (first,model.understanding.initial),retain_graph=True,allow_unused=True)
            assert norm(dq)>0 and norm(di)>0,'Four-frame object propagation disconnected'
            candidates=[o['candidate_spatial'].latent_tokens for o in outputs]
            spatial_grad=torch.autograd.grad(outputs[-1]['full']['gaussians'].float().sum(),candidates[0],retain_graph=True,allow_unused=True)[0]
            assert norm(spatial_grad)>0,'Four-frame spatial BPTT disconnected'
            for value in candidates:value.retain_grad()
            budget=((len(data)+c.global_batch-1)//c.global_batch)*c.epochs
            loss,metrics=sequence_loss(model,outputs,batch,perceptual,update,budget,diagnostic=True)
            assert bool(torch.isfinite(loss));loss.backward()
            assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
            names=['decoder.blocks','decoder.color_blocks','decoder.non_rgb','decoder.color_head','recurrent','camera_head','depth_adapter',
                'understanding.object_decoder','understanding.anchor_projection','understanding.token_key','understanding.visible','understanding.semantic_update']
            gradients={n:family_norm(model,n) for n in names};gradients['understanding.initial']=norm(model.understanding.initial.grad)
            for n,v in gradients.items():all_gradients[n]=max(all_gradients.get(n,0.),v)
            rejected=[]
            for o,value in zip(outputs,candidates):
                mask=~o['accepted']
                if mask.any():
                    assert value.grad is not None and norm(value.grad[:,mask])>0
                    rejected.append(norm(value.grad[:,mask]))
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
            before=model.understanding.initial.detach().clone();optimizer.step()
            delta=norm(model.understanding.initial.detach()-before);assert delta>0
            row=dict(sample_index=index,scene=batch['metadata']['scene'],loss=float(loss.detach()),schedule_index=update,
                last_to_first_query_gradient=norm(dq),last_to_initial_query_gradient=norm(di),last_to_first_spatial_gradient=norm(spatial_grad),initial_query_parameter_delta=delta,
                gradients=gradients,rejected_spatial_gradient_norms=rejected,metrics=metrics,
                frames=[dict(tokens=o['num_tokens'],gaussians=o['num_gaussians'],queries=o['full']['object_ids'].numel()) for o in outputs])
            reports.append(row);write(out/f'SAMPLE_{index}.json',row)
            for k,v in metrics.items():writer.add_scalar(k,v,iteration+1)
            print(json.dumps(dict(event='fixed_slot_update',sample=index,loss=row['loss'],initial_query_delta=delta)),flush=True)
            del before,loss,outputs,state,batch,candidates,first,dq,di,spatial_grad,o,value
            optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
        required=set(names)-{'understanding.visible'}
        assert all(all_gradients.get(n,0)>0 for n in required|{'understanding.initial'}),all_gradients
        del optimizer,groups;gc.collect();torch.cuda.empty_cache();model.eval()
        validation=Dataset(root/'sequence_manifest.json','val',root/'data_cache',c);batch=move_batch(validation[0],'cuda');state=None
        with torch.no_grad(),patch('scipy.optimize.linear_sum_assignment',side_effect=AssertionError('Inference called Hungarian')):
            from .infer import step
            for t in range(4):
                result,state=step(model,batch['inputs']['images'][t:t+1],batch['inputs']['intrinsics'][t:t+1],state)
                membership_check(result['full'],c)
                assert not state.objects.object_queries.requires_grad
                if t==1:
                    state.save(out/'STATE.pt');restored=State.load(out/'STATE.pt','cuda')
                    torch.testing.assert_close(restored.objects.object_queries,state.objects.object_queries);del restored
                del result
        del batch,state;gc.collect();torch.cuda.empty_cache()
        from .evaluate import evaluate
        receipt=evaluate(model,validation,perceptual,writer,2,out/'METRICS_SMOKE.json',limit=1,prefix='val_smoke')
        for key in ['discovery_precision','discovery_recall','birth_precision','birth_recall','identity_consistency','slot_identity_consistency','visibility_gate_mean']:
            assert 0<=receipt['objects'][key]<=1,(key,receipt['objects'][key])
        writer.flush();writer.close()
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        events=EventAccumulator(str(event_dir));events.Reload();tags=events.Tags()['scalars']
        assert 'val_smoke/step1/context/psnr' in tags and any('panoptic_pq' in k for k in tags)
        assert 'object/step4/free_query_count' in tags
        final=dict(status='PASSED',version=VERSION,hardware=hardware,full_width=True,full_BPTT=True,
            fixed_queries=100,token_children_share_membership=True,probability_normalized=True,
            optimizer_updates=2,inference_without_GT_or_Hungarian=True,metric_and_tensorboard_smoke='PASSED',
            samples=reports,gradient_max=all_gradients,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            tensorboard_run=event_dir.name,quality_gate=False,formal_training_submitted=False,seconds=time.monotonic()-start)
        write(out/'COMPLETE.json',final);print(json.dumps({k:v for k,v in final.items() if k not in ['samples','gradient_max']}),flush=True)
    except Exception:
        write(out/'FAILED.json',dict(status='FAILED',version=VERSION,hardware=hardware,traceback=traceback.format_exc(),peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        raise

if __name__=='__main__':main()
