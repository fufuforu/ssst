"""Behavior and gradient contracts for the complete GS-center/RoPE/group combination."""
from dataclasses import replace
import torch
from torch import nn
from .ome import ObjectMemoryExpansion,decode_records
from .gaussian_geometry import gs_metadata,group_inputs,scene_frame,quaternion_matrix
from .reconstruction import Reconstruction
from .vendor.s2tok.rope3d import weighted_weiszfeld,Rope3D


def decoder(c,device):
    # Real reconstruction-head implementation; avoid allocating full teacher.
    d=Reconstruction.__new__(Reconstruction);nn.Module.__init__(d);d.c=c
    d.geometry_head=nn.Linear(c.reconstruction_dim,c.children*10)
    d.appearance_head=nn.Linear(c.reconstruction_dim,c.children*13)
    with torch.no_grad():
        d.geometry_head.weight.mul_(.05);d.geometry_head.bias.zero_()
        d.geometry_head.bias.reshape(c.children,10)[:,6]=1
    return d.to(device)


def record(c,routes,device,decode):
    n=len(routes);channels=torch.zeros(n,c.id_slots+2,device=device)
    for i,word in enumerate(routes):
        if word>=0:channels[i,word]=1
    r=dict(tokens=torch.randn(n,c.reconstruction_dim,device=device,requires_grad=True),
        color_tokens=torch.randn(n,c.reconstruction_dim,device=device,requires_grad=True),
        anchors=torch.randn(n,3,device=device),radii=torch.full((n,),.1,device=device),channels=channels)
    with torch.no_grad():gs=decode.decode_tokens(r['tokens'][None],r['color_tokens'][None],r['anchors'][None],r['radii'][None])[0]
    return dict(r,**gs_metadata(gs,c.children,c.ome_median_iterations))


def metadata_matches(records,decode,c,atol=2e-5):
    scene=decode_records(decode,records,c.children)
    fresh=gs_metadata(scene['gaussians'][0],c.children,c.ome_median_iterations)
    for key,value in fresh.items():
        stored=torch.cat([r[key] for r in records])
        assert torch.allclose(stored,value,atol=atol,rtol=2e-5),key
    return scene


def contracts(c,device,decode=None):
    devices=[torch.cuda.current_device()] if device=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(20261207)
        if decode is None:decode=decoder(c,device)
        m=ObjectMemoryExpansion(c).to(device)
        assert not hasattr(m,'error_head') and not hasattr(m,'position')
        assert not any('gate' in name for name,_ in m.named_parameters() if name not in ('token_gate','color_gate'))
        old=record(c,[0,0,1,-1],device,decode);now=record(c,[0,0,2,-1],device,decode)
        originals=[{k:v.detach().clone() for k,v in r.items()} for r in (old,now)]
        out,loss,stats=m.append([old],now,decode)
        assert float(loss)==0 and stats['matched_tokens']==stats['updated_history_tokens']==2
        assert [len(r['tokens']) for r in out]==[4,4] and stats['retained_tokens']==4
        for key in ('tokens','color_tokens'):
            assert not torch.allclose(out[0][key][:2],old[key][:2])
            assert not torch.allclose(out[1][key][:2],now[key][:2])
            assert torch.equal(out[0][key][2:],old[key][2:])
            assert torch.equal(out[1][key][2:],now[key][2:])
        for j,original in enumerate((old,now)):
            for key in original:assert torch.equal(original[key],originals[j][key]),'input mutated: '+key
        for j,original in enumerate((old,now)):
            for key in ('anchors','radii','channels'):assert torch.equal(out[j][key],original[key])
            for key in ('gs_attributes','gs_center','gs_mass'):
                assert torch.equal(out[j][key][2:],original[key][2:]),'unobserved/new metadata changed'
        scene=metadata_matches(out,decode,c)
        # Later frames must read the re-decoded, updated historical GS state.
        third=record(c,[0,0,3,-1],device,decode)
        three,_,_=m.append(out,third,decode);metadata_matches(three,decode,c)
        assert sum(len(r['tokens']) for r in three)==12
        # Both messages are functions of PRE-update records; computing one
        # direction never changes the other direction's Q/K/V inputs.
        origin,radius=scene_frame(torch.cat((now['gs_center'],old['gs_center'])),torch.cat((now['gs_mass'],old['gs_mass'])),c.ome_radius_floor)
        args=(now['tokens'][:2],old['tokens'][:2],now['color_tokens'][:2],old['color_tokens'][:2],
            now['gs_center'][:2],old['gs_center'][:2],now['channels'][:2,0],old['channels'][:2,0],
            now['gs_attributes'][:2],old['gs_attributes'][:2],origin,radius)
        cm,hm,ccm,hcm=m._pair(*args)
        tg=.1*m.token_gate.tanh();cg=.1*m.color_gate.tanh()
        assert torch.allclose(out[0]['tokens'][:2],old['tokens'][:2]+tg*m.token_out(hm),atol=2e-6)
        assert torch.allclose(out[1]['color_tokens'][:2],now['color_tokens'][:2]+cg*m.color_out(ccm),atol=2e-6)
        # Unrelated object feature content must not cross ID groups.
        changed=dict(now,tokens=now['tokens'].detach().clone(),color_tokens=now['color_tokens'].detach().clone())
        changed['tokens'][2:]+=100;changed['color_tokens'][2:]-=100
        other,_,_=m.append([old],changed,decode)
        assert torch.allclose(out[0]['tokens'][:2],other[0]['tokens'][:2],atol=2e-6)
        # Same-token spatial change with identical features must affect Q/K.
        spatial=list(args);spatial[4]=args[4].clone();spatial[4][0,0]+=radius*.4
        moved=m._pair(*spatial)[0];assert not torch.allclose(cm,moved,atol=1e-7)
        translated=list(args);scale=3.;shift=args[4].new_tensor([13.,-4.,7.])
        translated[4]=args[4]*scale+shift;translated[5]=args[5]*scale+shift
        for ix in (8,9):
            translated[ix]=args[ix].clone()
            translated[ix][...,:3]=args[ix][...,:3]*scale+shift
            translated[ix][...,4:7]=args[ix][...,4:7]*scale
        translated[10]=origin*scale+shift;translated[11]=radius*scale
        invariant=m._pair(*translated)
        for expected,got in zip((cm,hm,ccm,hcm),invariant):
            assert torch.allclose(expected,got,atol=2e-4,rtol=2e-4),'pair coordinate frame mismatch'
        # Group input changes affect messages without changing spatial centers.
        grouped=list(args);grouped[8]=args[8].clone();grouped[8][0,:,4]*=2
        shaped=m._pair(*grouped)[0];assert not torch.allclose(cm,shaped,atol=1e-7)
        # Values retain the original token/color paths. Gradient reaches group
        # encoder/QK fusion and both original values through RGB-like GS output.
        objective=scene['gaussians'].square().mean();objective.backward()
        for family in ['query','key','value','color_value','group_encoder','group_query','group_key','token_out','color_out']:
            grads=[p.grad for p in getattr(m,family).parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads) and sum(float(g.abs().sum()) for g in grads)>0,family
        before=m.group_encoder.mlp[0].weight.detach().clone();torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=0).step()
        assert not torch.equal(before,m.group_encoder.mlp[0].weight)
        # Geometric center/attributes cannot transmit gradients into GS inputs.
        attrs=now['gs_attributes'].detach().clone().requires_grad_();center=now['gs_center'].detach().clone().requires_grad_()
        radius_grad=radius.detach().clone().requires_grad_();m.zero_grad(set_to_none=True)
        m.group_encoder(attrs,center,radius_grad).square().sum().backward()
        assert attrs.grad is None and center.grad is None and radius_grad.grad is None
        assert m.group_encoder.mlp[0].weight.grad is not None
        # FP32 membership + BF16 tokens/attention cannot break index_copy or GS
        # state refresh. Real training has this mixed-precision boundary.
        mixed_a={k:v.to(torch.bfloat16) if k in ('tokens','color_tokens') else v for k,v in old.items()}
        mixed_b={k:v.to(torch.bfloat16) if k in ('tokens','color_tokens') else v for k,v in now.items()}
        with torch.autocast(device,dtype=torch.bfloat16):
            mixed,_,_=m.append([mixed_a],mixed_b,decode)
            assert mixed[0]['tokens'].dtype==torch.bfloat16
            assert all(torch.isfinite(v).all() for rec in mixed for v in rec.values())
        # Global translation/positive scale keep the common S2Tok frame and the
        # dimensionless group descriptors consistent in the same pair.
        with torch.no_grad():
            a=now['gs_attributes'].clone();centers=now['gs_center'].clone();factor=3.;shift=centers.new_tensor([13.,-4.,7.])
            b=a.clone();b[...,:3]=a[...,:3]*factor+shift;b[...,4:7]=a[...,4:7]*factor
            fa=group_inputs(a,centers,radius);fb=group_inputs(b,centers*factor+shift,radius*factor)
            assert torch.allclose(fa,fb,atol=2e-4,rtol=2e-4)
        # Child-order permutation must preserve effective position and pooled feature.
        perm=torch.randperm(c.children,device=device)
        features=m.group_encoder(now['gs_attributes'],now['gs_center'],radius)
        permuted=m.group_encoder(now['gs_attributes'][:,perm],now['gs_center'],radius)
        assert torch.allclose(features,permuted,atol=3e-6,rtol=3e-6)
        transparent=now['gs_attributes'].clone();transparent[:,0,3]=0
        low1=m.group_encoder(transparent,now['gs_center'],radius)
        transparent[:,0,:3]+=100
        low2=m.group_encoder(transparent,now['gs_center'],radius)
        assert torch.allclose(low1,low2,atol=2e-6,rtol=2e-6)
        first,_,_=m.append([],third,decode);assert len(first)==1 and torch.equal(first[0]['tokens'],third['tokens'])
        return dict(passed=True,device=device,checks=['simultaneous_preupdate_directions','both_spatial_and_color_updates','new_ID_unobserved_history_and_anchors_preserved','input_records_immutable','all_tokens_retained_three_frames','updated_GS_metadata_fresh','ID_content_isolation','GS_positions_affect_QK','GS_group_attributes_affect_QK','complete_pair_translation_scale_invariance','zero_opacity_GS_does_not_pollute_pool','group_QK_value_color_RGB_like_gradients','group_encoder_optimizer_update','geometry_inputs_detached','BF16_FP32_refresh_contract','group_translation_scale_and_child_permutation','independent_scene_reset','no_error_selection_or_token_specific_gate'])


def geometry_contracts(c,device):
    with torch.no_grad(),torch.autocast(device,enabled=False):
        # Weighted median, not a weighted mean: one high-opacity center dominates.
        xyz=torch.tensor([[[0.,0,0],[1.,0,0],[20.,0,0]]],device=device)
        w=torch.tensor([[.9,.05,.05]],device=device)
        gs=torch.zeros(3,23,device=device);gs[:,:3]=xyz[0];gs[:,3]=w[0];gs[:,4:7]=.1;gs[:,7]=1
        meta=gs_metadata(gs,3);assert float(meta['gs_center'].norm())<.01
        expected=weighted_weiszfeld(xyz,w,8)
        assert torch.allclose(meta['gs_center'],expected,atol=1e-6)
        gs[:,3]=0;meta=gs_metadata(gs,3);assert torch.isfinite(meta['gs_center']).all()
        gs[:,:3]=gs.new_tensor([100.,-20.,7.]);meta=gs_metadata(gs,3)
        assert torch.allclose(meta['gs_center'],gs[:1,:3],atol=1e-5)  # no absolute-world clamp
        origin,radius=scene_frame(meta['gs_center'],meta['gs_mass'],c.ome_radius_floor)
        assert torch.isfinite(origin).all() and radius>=c.ome_radius_floor
        q=torch.randn(7,4,device=device);q=q/q.norm(dim=-1,keepdim=True)
        assert torch.allclose(quaternion_matrix(q),quaternion_matrix(-q),atol=1e-6)
        r=quaternion_matrix(q);eye=torch.eye(3,device=device).expand(7,3,3)
        assert torch.allclose(r@r.transpose(-1,-2),eye,atol=2e-6)
        # Exact S2Tok channel layout; shared translations cancel in Q.K, and
        # coordinate scaling cancels against the common wavelengths.
        rope=Rope3D(c.ome_rope_pairs_per_axis).to(device);h=c.ome_dim
        x=torch.randn(1,1,3,h,device=device);k=torch.randn(1,1,4,h,device=device)
        xp=torch.randn(1,3,3,device=device);kp=torch.randn(1,4,3,device=device)
        top=torch.ones(1,3,device=device);bottom=top*24;kt=torch.ones(1,4,device=device);kb=kt*24
        a=rope(x,xp,top,bottom);b=rope(k,kp,kt,kb)
        shifted_a=rope(x,xp+2,top,bottom);shifted_b=rope(k,kp+2,kt,kb)
        assert torch.allclose(a@b.transpose(-1,-2),shifted_a@shifted_b.transpose(-1,-2),atol=2e-4,rtol=1e-4)
        assert torch.allclose(a,rope(x,xp*3,top*3,bottom*3),atol=1e-5,rtol=1e-5)
        assert torch.allclose(a.norm(dim=-1),x.norm(dim=-1),atol=2e-6)
        assert torch.equal(a[...,6*c.ome_rope_pairs_per_axis:],x[...,6*c.ome_rope_pairs_per_axis:])
    return ['opacity_weighted_geometric_median_vs_mean','Weiszfeld_reference_parity','transparent_and_coincident_fallback','no_world_coordinate_clamping','quaternion_wxyz_sign_and_rotation_matrix','RoPE_relative_translation_and_uniform_scale','RoPE_norm_and_unrotated_tail']


def gpu_contract(model):
    devices=[torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        report=contracts(model.c,'cuda',model.reconstruction)
        report['checks']+=geometry_contracts(model.c,'cuda')
    return report
