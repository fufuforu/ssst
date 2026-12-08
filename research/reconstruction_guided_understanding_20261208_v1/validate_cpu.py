import json,copy,hashlib
from pathlib import Path
from types import SimpleNamespace
import torch
from common import ROOT,write
from streamid.config import Config
from streamid.history_understanding import HistoryUnderstanding
from streamid.gaussian_geometry import gs_metadata
from streamid.losses import frame_loss
torch.set_num_threads(1);torch.manual_seed(42)
c=Config();c.object_dim=12;c.reconstruction_dim=12
def old_record():
    gs=torch.zeros(8,16,23);gs[...,:3]=torch.randn(8,16,3);gs[...,3]=.7;gs[...,4:7]=.02;gs[...,7]=1
    return dict(tokens=torch.randn(8,12),channels=torch.zeros(8,258),**gs_metadata(gs.flatten(0,1),16))
old=old_record();old['channels'][:,0]=.9
q=torch.randn(5,12,requires_grad=True);centers=torch.randn(5,3);logits=torch.randn(8,5,requires_grad=True);source=torch.arange(8)
checks=[]
for v in ['U1','U2','U3']:
    h=HistoryUnderstanding(c,v);assert torch.equal(h.refine(q,centers),q);assert torch.equal(h.complete(q,logits,source),logits)
    hist=h.token(old['tokens'])+h.group(torch.randn(8,256))+h.position(old['gs_center'])
    h.context=dict(token=hist,old=old,origin=torch.zeros(3),radius=torch.ones(()),visible=torch.tensor([0]),soft=torch.ones(256,256,256)*.1)
    assert torch.equal(h.refine(q,centers),q),'Zero-init must be exact'
    if v in ['U2','U3']:assert torch.equal(h.complete(q,logits,source),logits)
    with torch.no_grad():h.out.weight.normal_(0,.01)
    out=h.refine(q,centers);assert not torch.equal(out,q)
    loss=out.square().mean()
    if v in ['U2','U3']:
        with torch.no_grad():h.completion_gate[-1].weight.normal_(0,.01)
        result=h.complete(q,logits,source);assert torch.isfinite(result).all();loss=loss+result.square().mean()
        h.context['visible']=torch.empty(0,dtype=torch.long);assert torch.equal(h.complete(q,logits,source),logits)
    loss.backward();assert q.grad is not None and torch.isfinite(q.grad).all()
    assert old['tokens'].grad is None
    h.context=None;assert torch.equal(h.refine(q,centers),q)
    checks.append(v+':nohistory_exact_zero_init_evidence_fallback_gradient_reset')
# Generated queries use current source support and the identical original A2 many-to-one loss.
cfg=Config();classes=torch.randn(5,21,requires_grad=True);masks=torch.sigmoid(torch.randn(5,4,4,requires_grad=True));sem=torch.full((4,4),2,dtype=torch.long);inst=torch.ones(4,4,dtype=torch.long)
support=dict(source_indices=torch.arange(16),source_superpoint_ids=torch.zeros(16,dtype=torch.long),num_superpoints=1,stuff_indices=(1,2))
base=frame_loss(classes,masks,sem,inst,cfg,support=support)
mapping=dict(support,query_indices=torch.tensor([0]));mapped=frame_loss(classes,masks,sem,inst,cfg,support=mapping)
for name in ['classification','mask_bce','mask_dice','matched_ids','thing_valid']:assert torch.equal(base[name],mapped[name])
generated=dict(support,source_indices=torch.cat((support['source_indices'],support['source_indices'])),source_superpoint_ids=torch.cat((support['source_superpoint_ids'],torch.ones(16,dtype=torch.long))),num_superpoints=2,query_indices=torch.tensor([0,4]),generated_indices=(4,))
matched=frame_loss(classes,masks,sem,inst,cfg,support=generated);assert matched['matched_ids'][4]==1 and matched['labels'][4]==2 and matched['matched_ids'][1]==0
(matched['classification']+matched['mask_bce']+matched['mask_dice']).backward();assert classes.grad is not None
checks+=['A2_query_index_mapping_identity_exact','generated_Query_uses_current_GT_source_support_only_during_loss','no_new_loss_or_ID_inheritance']
# Test history generation without anyGT: current pixels + predicted soft history only.
guide=HistoryUnderstanding(c,'U3');hist=guide.token(old['tokens']);soft=torch.zeros(256,256,256);soft[0].view(-1)[torch.arange(32)]=.9
guide.context=dict(token=hist,old=old,visible=torch.tensor([0]),soft=soft,geometry=dict(grid=(4,4)))
pixels=torch.arange(128);sup=dict(source_indices=pixels,source_superpoint_ids=torch.zeros(128,dtype=torch.long),num_superpoints=1,stuff_indices=(1,2))
qq=torch.randn(1,3,12);pp=torch.zeros_like(qq);memory=torch.randn(1,16,12)
newq,newp,news=guide.generate_queries(qq,pp,sup,torch.arange(8),memory,{})
assert newq.shape==(1,4,12) and news['query_indices'].tolist()==[0,3] and news['generated_indices']==(3,)
assert torch.equal(newq[:,:3],qq) and set(news['source_indices'].tolist())<=set(pixels.tolist())
newq[:,3].square().mean().backward();assert any(p.grad is not None and p.grad.abs().sum()>0 for p in guide.generate.parameters())
guide.context['visible']=torch.empty(0,dtype=torch.long);assert guide.generate_queries(qq,pp,sup,torch.arange(8),memory,{})[0].shape==qq.shape
checks+=['U3_synthetic_generation_current_visibility_only','U3_generated_module_backward','U3_invisible_history_does_not_generate']
manifest=json.loads((ROOT/'BASE_SOURCE.json').read_text());changed=[]
for name,hash in manifest.items():
    if hashlib.sha256((ROOT/'source'/name).read_bytes()).hexdigest()!=hash:changed.append(name)
assert set(changed)=={'streamid/objects.py','streamid/losses.py'},changed
for name in ['reconstruction.py','ome.py','gaussian_geometry.py','explicit_identity.py','explicit_runtime.py','rendering.py','evaluation_cameras.py']:
    assert 'streamid/'+name not in changed
write(ROOT/'validation/CPU_VALIDATION.json',dict(passed=True,checks=checks,modified_original_files=changed,GPU_verified=False))
print('CPU PASSED',checks)
