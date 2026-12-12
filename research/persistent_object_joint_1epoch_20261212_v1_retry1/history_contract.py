"""Controlled integration test only; never imported by formal training.

Classifier, mask-projection values and ID decisions are explicit test doubles.
Their Jacobians remain real for classifier/membership gradient checks. Decoder,
q_base fusion, residual updater, losses, competition and state commits are the
production implementation. The rasterizer/OME are tested separately by the
unaltered full-model eight-GPU gates; this fixture supplies deterministic masks.
"""
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from joint_model import attach_arm
from streamid.objects import Objects
from streamid.identity import ObjectMemory
from streamid.explicit_identity import ExplicitIdentity
from streamid.losses import understanding_loss
from streamid.sequential_front import merge_frame_results
from ugo_model import GuidedModel


def run_contract(c,arm,device='cpu'):
    if arm not in ('B','C'):raise ValueError(arm)
    torch.manual_seed(42)
    obj=Objects(c).to(device).eval()
    wrapper=SimpleNamespace(c=c,objects=obj);attach_arm(wrapper,arm);obj.to(device)
    identity=ExplicitIdentity(c,nn.Sequential(nn.LayerNorm(c.object_dim),nn.Linear(c.object_dim,c.id_feature_dim)).state_dict()).to(device).eval()
    base_rng=torch.Generator(device=device).manual_seed(67)
    seed=torch.randn(1,4,c.object_dim,device=device,generator=base_rng)
    def initialize(memory,geometry,clouds):
        obj.last_query_support=[dict(source_indices=torch.arange(4,device=device),source_superpoint_ids=torch.tensor([0,0,1,1],device=device),num_superpoints=2,stuff_indices=(2,3))]
        obj.last_centers=torch.zeros(4,3,device=device)
        return seed,torch.zeros_like(seed),[2]
    obj.initialize_queries=initialize
    geom=dict(features=[torch.randn(1,1,4,c.feature_dim,device=device,generator=base_rng) for _ in range(4)],grid=(2,2),
        input_rgb=torch.rand(1,1,3,2,2,device=device,generator=base_rng),intrinsics=torch.eye(3,device=device)[None,None],c2w=torch.eye(4,device=device)[None,None])
    mode={'class':2,'new':False};head_inputs=[]
    def classifier(module,args,output):
        if len(output)>=4:head_inputs.append(args[0])
        target=torch.zeros_like(output);target[:,mode['class']]=2.
        return output-output.detach()+target
    def anchors(module,args,output):
        target=torch.zeros_like(output);target[:,0]=1.
        return output-output.detach()+target
    def tokens(module,args,output):
        target=torch.zeros_like(output);target[:,0]=1.;target[:,1]=.7
        if len(target)>=4:target[-2:,0]=-1.
        return output-output.detach()+target
    def associate(features,history,words):
        n=len(features);s=len(words);pn=features.new_full((n,),1. if mode['new'] or not s else .01)
        old=features.new_full((n,s),1/max(s,1));lp=features.new_full((n,c.id_slots+1),-1e4)
        if s:lp[:,words]=(1-pn).clamp_min(1e-10).log()[:,None]+old.log()
        lp[:,-1]=pn.clamp_min(1e-10).log()
        return dict(words=words,p_new=pn,old_prob=old,log_probs=lp)
    class RasterFixture:
        def __call__(self,gs,features,*args,**kwargs):
            mask=features.mean(1)[:,None,:,None,None].expand(-1,1,-1,2,2)
            return dict(masks=mask,alpha=features.new_ones(1,1,1,2,2))
    class OMEFixture:
        def append(self,records,record,reconstruction):return records+[record],None,{}
    model=SimpleNamespace(c=c,objects=obj,identity=identity,memory=ObjectMemory(),time=0,scene_records=[],ome=OMEFixture(),reconstruction=None,renderer=RasterFixture())
    def decode():
        out=obj(geom,torch.arange(4,device=device)[None,None],[{}],obj.persistent_state,identity,None)
        out.update(geometry=geom,tokens=seed[:,None],gaussians=seed.new_zeros(1,1,4*c.children,23))
        return out
    handles=[obj.classifier.register_forward_hook(classifier),obj.anchor_projection.register_forward_hook(anchors),obj.object_projection.register_forward_hook(tokens)]
    original_associate=identity.associate
    versions=[p._version for p in obj.parameters()]
    try:
        with patch.object(identity,'associate',side_effect=associate),patch('ugo_model.record_from_frame',side_effect=lambda result,t,channels,*args:dict(tokens=result['tokens'][0,t].detach(),channels=channels.detach())):
            first=decode();a=GuidedModel.transition(model,first)
            assert a['global_ids'][a['local_prediction']['kept']].tolist()==[0]
            previous=obj.persistent_state.memory.states[0].query.clone()
            second=decode();support=second['query_support'][0]
            assert support['observed_states'].tolist()==[True]
            assert len(support['observation_groups'][0])==2,'Many-to-one aggregation branch not exercised'
            assert bool(second['query_valid'][0,0,0])
            assert not torch.equal(second['object_tokens'][0,0,0].detach(),previous),'Observed q_base did not change'
            b=GuidedModel.transition(model,second)
            assert b['global_ids'][b['local_prediction']['kept']].tolist()==[0]
            assert obj.persistent_state.memory.states[0].last_seen==1
            assert len(obj.persistent_state.memory.states)==1 and support['duplicate_commits']==0
            observed_output=second['object_tokens'][0,0,0].detach().clone()
            # An explicit NEW decision must not overwrite an unobserved record.
            mode['new']=True
            third=decode();assert not bool(third['query_support'][0]['observed_states'].any())
            assert torch.equal(third['object_tokens'][0,0,0].detach(),observed_output)
            assert not bool(third['query_valid'][0,0,0])
            d=GuidedModel.transition(model,third)
            assert d['global_ids'][d['local_prediction']['kept']].tolist()==[1]
            assert obj.persistent_state.memory.states[0].last_seen==1
            assert torch.equal(obj.persistent_state.memory.states[0].query,observed_output)
            # Invalid observations cannot update history even under EXIST IDs.
            before={k:(v.query.clone(),v.last_seen) for k,v in obj.persistent_state.memory.states.items()}
            mode.update(new=False,**{'class':20})
            fourth=decode();assert not bool(fourth['query_support'][0]['observed_states'].any())
            e=GuidedModel.transition(model,fourth);assert not bool(e['local_prediction']['kept'].any())
            for k,(value,time) in before.items():
                assert torch.equal(obj.persistent_state.memory.states[k].query,value) and obj.persistent_state.memory.states[k].last_seen==time
            # Values remain controlled, but classification and Membership use
            # the real heads' gradients and actual persistent loss assignment.
            merged=merge_frame_results([first,second])
            supervision=dict(c2w=torch.eye(4,device=device).repeat(2,1,1),k=torch.eye(3,device=device).repeat(2,1,1),
                semantic=torch.full((2,2,2),2,device=device,dtype=torch.long),instance=torch.full((2,2,2),11,device=device,dtype=torch.long))
            # End the ID stub before loss: the trainable production Explicit-ID
            # head must receive actual positive/EXIST supervision and gradients.
        assert identity.associate==original_associate
        terms,diag=understanding_loss(model,merged,supervision,RasterFixture())
        assert int(diag['matches'][1]['matched_ids'][0])==11
        assert torch.isfinite(terms['total']) and float(terms['production_id_prediction'])>0
        targets=[obj.classifier.weight,obj.object_projection.weight,identity.new_gate[-1].weight]
        names=['classification','membership','explicit_id']
        if arm=='C':targets.append(obj.persistent_state.delta[-1].weight);names.append('updater')
        # Credit to historical readout must be nonzero, not just a birth token.
        grad_hist=torch.autograd.grad(terms['total'],head_inputs[1],retain_graph=True)[0][0]
        assert torch.isfinite(grad_hist).all() and float(grad_hist.abs().sum())>0
        grads=torch.autograd.grad(terms['total'],targets,allow_unused=True)
        norms={name:float(g.abs().sum()) if g is not None else 0. for name,g in zip(names,grads)}
        assert all(v>0 for v in norms.values()),norms
        assert versions==[p._version for p in obj.parameters()],'Test mutated model parameters'
        return dict(status='PASS',arm=arm,controlled_fixture=True,GT_used_only_in_loss=True,production_routing_unchanged=True,
            object_dim=c.object_dim,object_layers=c.object_layers,EXIST_history_updated=True,observations_aggregated=2,
            NEW_preserves_unobserved_state=True,invalid_observations_preserve_state=True,unique_ID_commit=True,
            historical_readout_gradient=float(grad_hist.abs().sum()),gradient_L1=norms,
            unpatched_Explicit_ID_loss=True,parameter_values_unchanged=True,observed_output_checksum=float(observed_output.double().sum()),
            test_doubles=['query initialization','class and Membership output values (real Jacobians)','forward-only association decisions','rasterizer','OME append'])
    finally:
        for h in handles:h.remove()
        obj.persistent_state.clear()
