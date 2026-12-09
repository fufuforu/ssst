from pathlib import Path
import sys,json,hashlib,copy
from dataclasses import replace
from unittest.mock import patch
import torch
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
from streamid.config import Config
from streamid.retokenization import ObjectRetokenization,reliable_routes,support_anchors,cat_records
from streamid.verify_ome import decoder,record,metadata_matches
from streamid.ome import ObjectMemoryExpansion,decode_records
from streamid.admission import Admission

def contracts(device='cpu'):
    torch.manual_seed(7);torch.set_num_threads(2)
    c=Config(reconstruction_dim=32,ome_dim=24,ome_group_dim=16,ome_rope_pairs_per_axis=4,id_slots=8,children=4,checkpoint_blocks=True,retoken_variant='R2')
    d=decoder(c,device)
    old=record(c,[0,0,1,-1,8],device,d);now=record(c,[0,0,2,-1,8],device,d)
    now['channels'][3,0]=.6;now['channels'][3,1]=.55
    old['channels'].requires_grad_();now['channels'].requires_grad_()
    original=[{k:v.detach().clone() for k,v in x.items()} for x in [old,now]]
    m=ObjectRetokenization(c).to(device).train()
    keep=torch.tensor([True,False,True,True,True],device=device)
    def select(controller,*args,**kwargs):
        controller.last_keep=keep
        return [],{}
    with patch.object(Admission,'apply',select):
        out,_,stats=m.append([old],now,d,context=dict(model=None,image=None,geometry=None,K=None))
    assert stats['generated_tokens']==3 and stats['replaced_source_tokens']==4
    assert sum(len(x['tokens']) for x in out)==9 and stats['budget_difference']==0
    scene=metadata_matches(out,d,c)
    assert scene['gaussians'].shape==(1,36,23)
    for k in old:assert torch.equal(out[0][k],old[k][2:]),'Unobserved/Stuff changed: '+k
    for k in now:assert torch.equal(out[1][k],now[k][2:]),'New/ambiguous/Stuff changed: '+k
    for src,ref in zip([old,now],original):
        for k in src:assert torch.equal(src[k],ref[k]),'Input mutated: '+k
    loss=scene['gaussians'][...,:7].square().mean()+scene['gaussians'][...,11:].square().mean()
    loss.backward(retain_graph=True)
    for src in [old,now]:
        for key in ['tokens','color_tokens']:
            assert src[key].grad is not None and src[key].grad[:2].abs().sum()>0
    for module in [m.fusion.group_encoder,m.anchor_query,m.fusion.query,m.fusion.key,m.fusion.value,m.fusion.color_value]:
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())
    assert all(src['channels'].grad is None or src['channels'].grad.abs().sum()==0 for src in [old,now]),'RGB leaked into membership'
    channel_loss=sum(x['channels'].sum() for x in out);channel_loss.backward()
    assert all(src['channels'].grad is not None and src['channels'].grad.abs().sum()>0 for src in [old,now])
    checks=['ID0_supported','ambiguous_and_new_ID_and_Stuff_preserved','unobserved_object_unchanged','functional_input_immutability','exact_fixed_budget_9_tokens','real_decoder_and_metadata_parity','RGB_gradients_to_both_source_geometry_and_color','RGB_gradients_to_group_encoder_and_anchor_query','RGB_membership_gradient_isolation','membership_gradients_retained']
    source=cat_records([old,now]);a=support_anchors(source,3)
    shifted=dict(source)
    factor=3.;translation=torch.tensor([2.,-7,1],device=device)
    shifted['gs_attributes']=source['gs_attributes'].clone()
    shifted['gs_attributes'][...,:3]=factor*source['gs_attributes'][...,:3]+translation
    shifted['gs_attributes'][...,4:7]*=factor;shifted['radii']=source['radii']*factor
    b=support_anchors(shifted,3)
    assert torch.allclose(b[0],a[0]*factor+translation,atol=2e-5)
    assert torch.allclose(b[1],a[1]*factor,atol=2e-5)
    assert len(support_anchors(source,None)[0])<=len(source['tokens'])
    invisible=dict(source,gs_attributes=source['gs_attributes'].clone());invisible['gs_attributes'][...,3]=0
    assert support_anchors(invisible,3) is None
    duplicates={k:torch.cat([v,v],0) for k,v in source.items()}
    u=support_anchors(source,None);v=support_anchors(duplicates,None)
    assert u[2]['occupied_voxels']==v[2]['occupied_voxels'] and len(u[0])==len(v[0])
    checks+=['anchor_uniform_scale_and_translation_equivariance','R3_bounded_support_cover','transparent_support_explicit_fallback','duplicate_GS_do_not_inflate_capacity']
    c0=replace(c,retoken_variant='R0');control=ObjectMemoryExpansion(c0).to(device);r0=ObjectRetokenization(c0).to(device);r0.load_state_dict(control.state_dict(),strict=False)
    a,_,_=control.append([old],now,d);b,_,_=r0.append([old],now,d)
    for x,y in zip(a,b):
        for k in x:assert torch.equal(x[k],y[k])
    checks+=['R0_original_OME_bitwise_parity']
    # R1 and R2 read exactly the same pre-OME sources/budget probe.
    r1=ObjectRetokenization(replace(c,retoken_variant='R1')).to(device);r1.load_state_dict(m.state_dict())
    with patch.object(Admission,'apply',select):
        selected,_,_=r1.append([old],now,d,context=dict(model=None,image=None,geometry=None,K=None))
    assert sum(len(x['tokens']) for x in selected)==sum(len(x['tokens']) for x in out)
    checks+=['same_weight_R1_R2_exact_budget']
    # Exercise the actual training scene builder: compressed final scene and
    # immutable first prefix, rather than only testing the standalone module.
    from streamid.model import Model
    from types import SimpleNamespace
    ctrain=replace(c,tokens_per_frame=5)
    stub=SimpleNamespace(c=ctrain,ome=m,reconstruction=d,training=True)
    result={k:torch.stack([old[src],now[src]],0)[None] for k,src in [('tokens','tokens'),('color_tokens','color_tokens'),('anchors','anchors'),('anchor_radii','radii')]}
    result['gaussians']=torch.stack([d.decode_tokens(x['tokens'][None],x['color_tokens'][None],x['anchors'][None],x['radii'][None])[0] for x in [old,now]])[None]
    result['geometry']=dict(depth=torch.ones(1,2,4,4,1,device=device),depth_confidence=torch.ones(1,2,4,4,device=device),c2w=torch.eye(4,device=device)[None,None].repeat(1,2,1,1),intrinsics=torch.eye(3,device=device)[None,None].repeat(1,2,1,1),input_rgb=torch.zeros(1,2,3,4,4,device=device))
    channels=torch.cat([old['channels'],now['channels']]).repeat_interleave(c.children,0)[None]
    with patch.object(Admission,'apply',select):scenes,metrics=Model.training_scenes(stub,result,channels)
    assert scenes[0]['num_tokens']==5 and scenes[1]['num_tokens']==9 and metrics['scene_tokens']==9
    first=scenes[0]['gaussians'].detach().clone()
    altered=dict(result,tokens=result['tokens'].clone());altered['tokens'][:,1]+=10
    with patch.object(Admission,'apply',select):changed,_=Model.training_scenes(stub,altered,channels)
    assert torch.equal(first,changed[0]['gaussians'])
    checks+=['actual_training_scenes_use_compressed_final_representation','future_token_change_cannot_alter_saved_online_prefix']
    return dict(passed=True,device=device,checks=checks,budget_probe='mocked in unit contracts; real renderer tested separately in GPU gate')

if __name__=='__main__':
    p=R/'validation/CPU_VALIDATION.json'
    try:out=contracts();p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
    except Exception:
        import traceback
        p.write_text(json.dumps(dict(passed=False,traceback=traceback.format_exc()),indent=2));raise
