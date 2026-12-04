"""Behavioral contracts shared by CPU validation and eight-rank GPU preflight."""
from dataclasses import replace
import torch
from .ome import ObjectMemoryExpansion,decode_records


def record(c,routes,device):
    n=len(routes);channels=torch.zeros(n,c.id_slots+3,device=device)
    for i,route in enumerate(routes):channels[i,route if route>=0 else -1]=1
    return dict(tokens=torch.randn(n,c.reconstruction_dim,device=device,requires_grad=True),
        color_tokens=torch.randn(n,c.reconstruction_dim,device=device,requires_grad=True),
        anchors=torch.randn(n,3,device=device),radii=torch.ones(n,device=device)*.1,channels=channels)


def contracts(c,device):
    # Preserve the caller's training RNG: validation must not change seed parity.
    devices=[torch.cuda.current_device()] if device=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(20261205)
        old=record(c,[0,0,1,-1],device);now=record(c,[0,0,2,-1],device)
        update=ObjectMemoryExpansion(replace(c,ome_mode='update')).to(device)
        assert not hasattr(update,'error_head')
        off=ObjectMemoryExpansion(replace(c,ome_mode='off')).to(device)
        baseline,_,_=off.append([old],now)
        assert all(torch.equal(baseline[0][k],old[k]) and torch.equal(baseline[1][k],now[k]) for k in old)
        out,loss,stats=update.append([old],now)
        assert stats['matched_tokens']==2 and stats['updated_history_tokens']==2
        assert [len(r['tokens']) for r in out]==[4,4] and float(loss)==0
        for key in ('tokens','color_tokens'):
            assert not torch.allclose(out[0][key][:2],old[key][:2])
            assert not torch.allclose(out[1][key][:2],now[key][:2])
            assert torch.equal(out[0][key][2:],old[key][2:])
            assert torch.equal(out[1][key][2:],now[key][2:])
        # Changing a different object's observations cannot affect this object.
        changed=dict(now,tokens=now['tokens'].detach().clone(),color_tokens=now['color_tokens'].detach().clone())
        changed['tokens'][2:]+=100;changed['color_tokens'][2:]-=100
        other,_,_=update.append([old],changed)
        assert torch.allclose(out[0]['tokens'][:2],other[0]['tokens'][:2],atol=1e-6)
        # Prefix outputs are functional: updating the scene never mutates an
        # already-emitted record, and attention exchanges each branch's values.
        assert torch.equal(baseline[0]['tokens'],old['tokens'])
        color_changed=dict(now,color_tokens=now['color_tokens']+1)
        color_other,_,_=update.append([old],color_changed)
        # LayerNorm is invariant to a constant shift; change feature content.
        color_changed=dict(now,color_tokens=now['color_tokens']*torch.linspace(.1,2,c.reconstruction_dim,device=device))
        color_other,_,_=update.append([old],color_changed)
        assert not torch.allclose(out[0]['color_tokens'][:2],color_other[0]['color_tokens'][:2],atol=1e-7)
        objective=sum(r['tokens'].square().mean()+r['color_tokens'].square().mean() for r in out)
        objective.backward()
        families=('query','key','value','color_value','token_out','color_out','position')
        for name in families:
            grads=[p.grad for p in getattr(update,name).parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads) and sum(float(g.abs().sum()) for g in grads)>0,name
        before=update.token_out.weight.detach().clone()
        torch.optim.SGD(update.parameters(),lr=.01).step()
        assert not torch.equal(before,update.token_out.weight)
        # Mixed precision + FP32 membership weights must preserve record dtypes.
        with torch.autocast(device,dtype=torch.bfloat16):
            mixed_a={k:v.to(torch.bfloat16) if k in ('tokens','color_tokens') else v for k,v in old.items()}
            mixed_b={k:v.to(torch.bfloat16) if k in ('tokens','color_tokens') else v for k,v in now.items()}
            mixed,_,_=update.append([mixed_a],mixed_b)
            assert mixed[0]['tokens'].dtype==torch.bfloat16 and torch.isfinite(mixed[0]['tokens']).all()
        # Low-confidence membership attenuates updates without changing count.
        soft_a=dict(old,channels=old['channels']*.01);soft_b=dict(now,channels=now['channels']*.01)
        soft,_,_=update.append([soft_a],soft_b)
        hard,_,_=update.append([old],now)
        assert (soft[0]['tokens']-old['tokens']).norm()<(hard[0]['tokens']-old['tokens']).norm()
        full=ObjectMemoryExpansion(replace(c,ome_mode='full')).to(device)
        # Force low scores: existing object gets one fallback survivor, while
        # genuinely new IDs and unrouted tokens always survive.
        with torch.no_grad():
            full.error_head[-1].weight.zero_();full.error_head[-1].bias.fill_(-10)
        selected,error,fs=full.append([old],now)
        assert len(selected[0]['tokens'])==4 and len(selected[1]['tokens'])==3
        assert fs['retained_tokens']==3 and error.requires_grad and torch.isfinite(error)
        assert torch.equal(selected[1]['anchors'][-2:],now['anchors'][-2:])
        full.zero_grad(set_to_none=True);error.backward()
        assert full.error_head[-1].bias.grad.abs().sum()>0
        # The error objective is confined to the predictor; it cannot distort
        # the features from which its detached target is constructed.
        assert all(p.grad is None for n,p in full.named_parameters() if not n.startswith('error_head.'))
        with torch.no_grad():full.error_head[-1].bias.fill_(10)
        all_kept,_,_=full.append([old],now)
        assert len(all_kept[1]['tokens'])==4
        # No historical state is shared between independent clips.
        first,_,_=full.append([],now);assert len(first)==1 and torch.equal(first[0]['tokens'],now['tokens'])
        return dict(passed=True,device=device,checks=['off_exact_record_parity','both_directions_update','color_values_exchanged','new_ID_and_unobserved_history_preserved','cross_ID_isolation','input_records_immutable','attention_gradients_and_optimizer_update','update_keeps_all_tokens','full_selection_low_high_scores','new_ID_and_unrouted_always_retained','error_head_gradient_and_target_detach','independent_scene_reset','BF16_records_FP32_membership_dtype_contract','soft_membership_attenuates_updates'])


def gpu_contract(model):
    report=contracts(model.c,'cuda')
    # Real heads: no-update token-memory decoding must reproduce local GS.
    c=model.c
    with torch.no_grad(),torch.autocast('cuda',enabled=False):
        a=record(c,[0,1,2,-1],'cuda');b=record(c,[0,1,2,-1],'cuda')
        separate=torch.cat([model.reconstruction.decode_tokens(r['tokens'][None],r['color_tokens'][None],r['anchors'][None],r['radii'][None]) for r in (a,b)],1)
        joined=decode_records(model.reconstruction,[a,b],c.children)
        error=float((joined['gaussians']-separate).abs().max())
        assert error<1e-5,error
    report['decoder_max_error']=error;return report
