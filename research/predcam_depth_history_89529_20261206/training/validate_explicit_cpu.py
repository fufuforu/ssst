import sys,json,copy,math
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
import torch
torch.set_num_threads(2)
from streamid.config import Config
from streamid.identity import Identity,ObjectMemory
from streamid.explicit_identity import ExplicitIdentity
from streamid.recipe import parameter_groups
checks=[]
c=Config(object_dim=32,id_feature_dim=32,id_dim=32,id_head_dim=8,id_layers=2,id_slots=8,checkpoint_blocks=False)
torch.manual_seed(42);legacy=Identity(c);rng=torch.get_rng_state();m=ExplicitIdentity(c,legacy.input_projection.state_dict())
assert torch.equal(rng,torch.get_rng_state());assert all(torch.equal(v,legacy.input_projection.state_dict()[k]) for k,v in m.projection.state_dict().items())
assert all(p.requires_grad for p in m.parameters());assert not any('decoder' in k or 'word_to_embed' in k for k in m.state_dict());checks.append('fresh_baseline_projection_no_RNG_change_no_learned_word_classifier')
x=torch.randn(3,4,32,requires_grad=True);ids=torch.tensor([[7,7,9,0],[7,7,11,0],[7,9,11,0]]);valid=ids>0
info=m.training_clip(x,ids,valid,torch.Generator().manual_seed(42));assert int(info['eligible'].sum())==6
assert info['memory_ids'][0,0]==info['memory_ids'][0,1] and info['targets'][1,0]==info['targets'][1,1]
assert info['targets'][1,2]==8 and info['targets'][2,2]!=8
assert torch.allclose(info['loss'],info['id_nll']+info['id_association']+.5*info['id_new_gate_bce'])
assert torch.isfinite(info['loss']);info['loss'].backward()
assert bool((x.grad[1:,:3].abs().sum(-1)>0).all()) and x.grad[0,:3].abs().sum()>0
assert m.projection[1].weight.grad.abs().sum()>0 and m.new_gate[-1].weight.grad.abs().sum()>0;checks.append('GT_multi_to_one_prefix_existing_NEW_loss_and_history_current_feature_gradients')
torch.manual_seed(42);info=m.training_clip(x.detach(),ids,valid,torch.Generator().manual_seed(42));future=x.detach().clone();future[2]+=100
other=m.training_clip(future,ids,valid,torch.Generator().manual_seed(42));assert torch.equal(info['logits'][:2],other['logits'][:2]);checks.append('no_future_feature_leakage')
permutation=torch.randperm(8);memory=info['memory_ids'];safe=memory.clone();safe[valid]=permutation[memory[valid]];times=torch.arange(3)[:,None].expand_as(ids)
a=m(x.detach(),times,valid,x.detach(),times,memory,valid);b=m(x.detach(),times,valid,x.detach(),times,safe,valid)
assert torch.allclose(a[...,:8],b[...,permutation],atol=2e-6) and torch.allclose(a[...,-1],b[...,-1],atol=2e-6);checks.append('history_word_permutation_equivariance')
opt=torch.optim.AdamW(m.parameters(),lr=1e-3);before={k:v.clone() for k,v in m.state_dict().items()};opt.step()
assert any(not torch.equal(v,before[k]) for k,v in m.state_dict().items() if k.startswith('projection.'))
assert any(not torch.equal(v,before[k]) for k,v in m.state_dict().items() if k.startswith('new_gate.'));checks.append('optimizer_updates_projection_and_NEW_gate')
clone=ExplicitIdentity(c,legacy.input_projection.state_dict());clone.load_state_dict(m.state_dict(),strict=True)
state=copy.deepcopy(opt.state_dict());otheropt=torch.optim.AdamW(clone.parameters(),lr=1e-3);otheropt.load_state_dict(state)
assert len(otheropt.state)==len(opt.state) and all(torch.equal(v,clone.state_dict()[k]) for k,v in m.state_dict().items());checks.append('identity_and_optimizer_roundtrip')
none=torch.zeros_like(valid);empty=m.training_clip(x.detach(),ids,none,torch.Generator().manual_seed(42));assert empty['loss']==0;empty['loss'].backward();checks.append('empty_matched_clip_finite_zero_backward')
# Same runtime assignment method as the real-streaming validated implementation.
memory=ObjectMemory();q=torch.randn(3,32);out=m.runtime(q,memory);chosen,debug=m.assign(out,set());assert chosen.tolist()==[0,1,2]
memory.append(q,chosen,torch.ones(3,dtype=torch.bool),torch.ones(3,20),torch.ones(3),0)
out=m.runtime(q,memory);assert out['words'].tolist()==[0,1,2];assert torch.allclose(out['log_probs'].exp().sum(-1),torch.ones(3),atol=1e-5)
z=m.associate(q[:0],q,chosen);assigned,_=m.assign(z,{0,1,2});assert len(assigned)==0;checks.append('runtime_predicted_memory_and_empty_queries')
assert abs(m.threshold-0.18864953517913818)<1e-15
out=dict(log_probs=torch.zeros(3,9),words=torch.tensor([0,1]),p_new=torch.tensor([.01,.02,.9]),old_prob=torch.tensor([[.8,.2],[.7,.3],[.99,.01]]))
assigned,debug=m.assign(out,{0,1});assert assigned.tolist()==[0,2,3] and debug['conflict_new']==1;checks.append('fixed_threshold_unique_conflict_assignment_no_recycling')
report=dict(passed=True,checks=checks,GPU_forward_verified=False,fresh_training=True,threshold_fixed_before_training=True)
(R/'EXPLICIT_CPU_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
