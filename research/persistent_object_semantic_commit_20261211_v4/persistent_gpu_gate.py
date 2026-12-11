"""Three real optimizer updates, component gradients, restore and RGB-only gates."""
import argparse,gc,hashlib,json,os,random,sys,time,traceback
from pathlib import Path
import numpy as np
import torch

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--branch',required=True)
    parser.add_argument('--variant',choices=['P1b'],required=True)
    parser.add_argument('--positions',default='0,4,168');args=parser.parse_args()
    root=Path(args.branch);sys.path[:0]=[str(root),str(root/'source'),str(root/'evaluation')]
    from common import load,frozen_hash,write,seed
    from train import objective
    from streamid.data import SequenceDataset,move_batch
    from streamid.persistent_state import PersistentStateUpdater
    path=root/'gates'/(args.variant+'_GPU_GATE.json');step=0;tick=time.time()
    checks={};rows=[];component_seen={};repeat_differences={}
    try:
        positions=[int(x) for x in args.positions.split(',')];assert len(positions)==3
        model=load(args.variant,'cuda',trained=False).train()
        digest=hashlib.sha256()
        for name,value in model.objects.persistent_state.state_dict().items():
            digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        reused=json.loads((root/'evaluation/P1b_step000_stageA_valid.json').read_text())
        assert digest.hexdigest()==reused['updater_sha256'], 'Reused initialization does not match fresh updater'
        checks['initial_readout_digest_matches_v3']=True
        assert torch.are_deterministic_algorithms_enabled() and os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (':4096:8',':16:8')
        checks['deterministic_runtime_enabled']=True
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for n,p in named]
        assert named and all(n.startswith('objects.persistent_state.') for n,p in named)
        base=frozen_hash(model);initial={n:p.detach().clone() for n,p in named}
        optimizer=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),weight_decay=.05)
        protocol=json.loads((root/'DATA_PROTOCOL.json').read_text())
        data=SequenceDataset(protocol['manifest'],'train',root/'runtime/data_cache')
        rows=[];component_seen={k:False for k in ('classification','mask_bce','mask_dice','id_prediction','production_id_prediction')}
        for step,position in enumerate(positions,1):
            batch=move_batch(data[position],'cuda');optimizer.zero_grad(set_to_none=True)
            total,terms,diagnostic,result=objective(model,batch,return_loss_terms=True)
            assert any(len(s['persistent_ids'])>0 for s in result['query_support']), 'No persistent history exercised'
            assert all(s.get('separate_persistent_readout') and not s['observation_tokens'].requires_grad for s in result['query_support'])
            component={}
            for key in component_seen:
                if terms[key].requires_grad:
                    grads=torch.autograd.grad(terms[key],params,retain_graph=True,allow_unused=True)
                    norm=sum(float(g.detach().float().square().sum()) for g in grads if g is not None)**.5
                    assert np.isfinite(norm);component[key]=norm;component_seen[key]|=norm>0
                else:component[key]=0.
            total.backward()
            grads=[p.grad for p in params if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads)
            norm=sum(float(g.float().square().sum()) for g in grads)**.5;assert norm>0
            assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step()
            assert all(s.get('duplicate_commits',0)==0 for s in result['query_support'])
            rows.append(dict(step=step,position=position,loss=float(total.detach()),gradient_l2=norm,component_gradient_l2=component,
                label_bindings=[r.get('ledger',{}) for r in diagnostic['matches']]))
            del total,terms,diagnostic,result,batch;model.reset();gc.collect()
        assert all(component_seen.values()),'Missing supervision gradient: '+str(component_seen)
        checks['three_updates_and_component_gradients']=True
        assert frozen_hash(model)==base
        changed=[n for n,p in named if not torch.equal(initial[n],p)];assert changed
        checks['frozen_hash_and_parameter_updates']=True
        state={k:v.detach().cpu().clone() for k,v in model.objects.persistent_state.state_dict().items()}
        checkpoint=root/'gates'/(args.variant+'_roundtrip.pt')
        payload=dict(variant=args.variant,step=3,state=state,optimizer=optimizer.state_dict(),frozen_sha256=base,
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state())
        torch.save(payload,checkpoint);restored=torch.load(checkpoint,map_location='cpu',weights_only=False)
        fresh=PersistentStateUpdater(model.c.object_dim,args.variant).cuda()
        fresh.load_state_dict(restored['state'],strict=True)
        assert all(torch.equal(v,fresh.state_dict()[k].cpu()) for k,v in state.items())
        # Restore optimizer into a fresh optimizer attached to restored parameters.
        restored_optimizer=torch.optim.AdamW(fresh.parameters(),lr=1e-4)
        restored_optimizer.load_state_dict(restored['optimizer'])
        assert len(restored_optimizer.state)==len(optimizer.state)
        expected_optimizer=optimizer.state_dict();actual_optimizer=restored_optimizer.state_dict()
        assert expected_optimizer['param_groups']==actual_optimizer['param_groups']
        for parameter,state_row in expected_optimizer['state'].items():
            for key,value in state_row.items():
                actual=actual_optimizer['state'][parameter][key]
                if torch.is_tensor(value):assert torch.equal(value.cpu(),actual.cpu())
                else:assert value==actual
        checks['fresh_updater_and_optimizer_restore']=True
        rgb=data[positions[0]]['inputs']['images'].cuda()
        model.eval();model.reset()
        with torch.no_grad():before=[model.step(rgb[i:i+1]) for i in range(2)]
        frozen_before=frozen_hash(model)
        model.objects.persistent_state=fresh.cuda();model.eval();model.reset()
        torch.set_rng_state(restored['cpu_rng']);torch.cuda.set_rng_state(restored['cuda_rng']);random.setstate(restored['python_rng']);np.random.set_state(restored['numpy_rng'])
        with torch.no_grad():after=[model.step(rgb[i:i+1]) for i in range(2)]
        for a,b in zip(before,after):
            torch.testing.assert_close(a['global_ids'],b['global_ids'],rtol=0,atol=0)
            for key in ('class_logits','token_membership'):torch.testing.assert_close(a[key],b[key],rtol=1e-4,atol=1e-5)
            assert b['global_ids'][b['local_prediction']['kept']].unique().numel()==int(b['local_prediction']['kept'].sum())
        assert frozen_hash(model)==frozen_before==base
        checks['checkpoint_two_frame_rgb_roundtrip']=True
        del before,after
        # Same-path repeat control distinguishes numerical nondeterminism from
        # a difference between training-prefix and step routing. IDs, Query
        # values and scene channels must match exactly; no relaxed tolerance.
        snapshots=[]
        for repeat in range(2):
            seed();model.reset();repeat_output=model.step(rgb[0:1])
            snapshots.append(dict(queries={w:s.query.clone() for w,s in model.objects.persistent_state.memory.states.items()},
                channels=model.scene()['channels'].clone(),ids=repeat_output['global_ids'].clone()))
            del repeat_output
        assert set(snapshots[0]['queries'])==set(snapshots[1]['queries'])
        repeat_differences['query_max_abs']=max((float((v-snapshots[1]['queries'][w]).abs().max()) for w,v in snapshots[0]['queries'].items()),default=0.)
        repeat_differences['channel_max_abs']=float((snapshots[0]['channels']-snapshots[1]['channels']).abs().max())
        torch.testing.assert_close(snapshots[0]['ids'],snapshots[1]['ids'],rtol=0,atol=0)
        for word,value in snapshots[0]['queries'].items():torch.testing.assert_close(value,snapshots[1]['queries'][word],rtol=0,atol=0)
        torch.testing.assert_close(snapshots[0]['channels'],snapshots[1]['channels'],rtol=0,atol=0)
        checks['same_path_rgb_repeat_exact']=True
        del snapshots
        # Exact shared-transition parity in eval mode, retaining a grad-enabled
        # prefix forward and the no-grad production step.
        seed();model.reset();prefix=model.forward_frame(rgb[0:1,None]);model.append_predicted(prefix)
        prefix_states={w:s.query.clone() for w,s in model.objects.persistent_state.memory.states.items()}
        prefix_channels=model.scene()['channels'].clone()
        seed();model.reset();model.step(rgb[0:1])
        assert set(prefix_states)==set(model.objects.persistent_state.memory.states)
        for w,value in prefix_states.items():torch.testing.assert_close(value,model.objects.persistent_state.memory.states[w].query,rtol=0,atol=0)
        torch.testing.assert_close(prefix_channels,model.scene()['channels'],rtol=0,atol=0)
        checks['training_inference_transition_exact']=True
        write(path,dict(checks=checks,same_path_repeat_differences=repeat_differences,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),status='GATE_PASSED',variant=args.variant,steps=rows,component_gradients_verified=component_seen,
            updated_parameters=changed,trainable_parameters=sum(p.numel() for p in params),frozen_sha256=base,
            checkpoint_restored_into_fresh_updater=True,optimizer_restored=True,RGB_roundtrip_verified=True,roundtrip_tolerance=dict(rtol=1e-4,atol=1e-5,IDs_exact=True),training_inference_transition_parity=True,
            original_parameters_frozen=True,duplicate_commits=0,RGB_only_frames=2,GPU=torch.cuda.get_device_name(),GPU_total_bytes=torch.cuda.get_device_properties(0).total_memory,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),node=os.uname().nodename,seconds=time.time()-tick))
        print(path)
    except Exception:
        write(path,dict(status='FAILED',variant=args.variant,step=step,checks=checks,steps=rows,component_gradients_verified=component_seen,same_path_repeat_differences=repeat_differences,traceback=traceback.format_exc(),seconds=time.time()-tick))
        raise
    finally:
        if 'model' in locals():model.reset()
        gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
