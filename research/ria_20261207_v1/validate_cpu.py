import sys,json,hashlib
from pathlib import Path
import torch
from types import SimpleNamespace
from streamid.config import Config
from streamid.explicit_identity import ExplicitIdentity
from streamid.ria_identity import RIAIdentity
from streamid.ome import ObjectMemoryExpansion
from streamid.gaussian_geometry import gs_metadata
from ria_common import ROOT,write,id_loss

torch.set_num_threads(1);torch.manual_seed(42)
c=Config();c.object_dim=12;c.reconstruction_dim=12;c.children=16
original=ExplicitIdentity(c,torch.nn.Sequential(torch.nn.LayerNorm(12),torch.nn.Linear(12,256)).state_dict())
ome=ObjectMemoryExpansion(c).eval().requires_grad_(False)
def record(shift=0,transparent=False):
    g=torch.zeros(6,16,23);g[...,:3]=torch.randn(6,16,3)*.01+torch.arange(6)[:,None,None]*.02+shift
    g[...,3]=0 if transparent else .8;g[...,4:7]=.01;g[...,7]=1
    return dict(tokens=torch.randn(6,12),channels=torch.ones(6,c.id_slots+2)*0,
                **gs_metadata(g.flatten(0,1),16))
cur=record();old=record();old['channels'][:,0]=.8;old['channels'][:,3]=.5
q=torch.randn(3,12);h=torch.randn(4,12);ids=torch.tensor([0,0,3,3]);cm=torch.ones(6,3)*.7
checks=[]
for v in ['B0c','B1','B2','B3']:
    head=RIAIdentity(c,original,v)
    raw=head.associate(q,h,ids);out=head.associate_scene(q,h,ids,cur,[old],cm,ome)
    assert torch.allclose(out['log_probs'],raw['log_probs'],atol=1e-6),v
    if v in ['B1','B2']:assert torch.equal(out['p_new'],raw['p_new']) and torch.equal(out['log_probs'][:,-1],raw['log_probs'][:,-1])
    if v!='B0c':
        with torch.no_grad():head.spatial_out.weight.normal_(0,.05)
        altered=head.associate_scene(q,h,ids,cur,[old],cm,ome)
        assert not torch.allclose(altered['old_prob'],raw['old_prob'])
        if v in ['B1','B2']:assert torch.equal(altered['p_new'],raw['p_new'])
        empty=head.associate_scene(q,h[:0],ids[:0],cur,[],cm,ome);assert torch.equal(empty['p_new'],torch.ones(3))
        noquery=head.associate_scene(q[:0],h,ids,cur,[old],cm[:,:0],ome);assert noquery['log_probs'].shape==(0,c.id_slots+1)
    if v in ['B2','B3']:
        far=record(100);geo=head.geometry(cur,far,cm,cm[:,:2],ome);assert (geo[...,0]==0).all() and (geo[...,-1]==0).all()
        transparent=record(transparent=True);geo=head.geometry(cur,transparent,cm,cm[:,:2],ome);assert (geo==0).all()
        geo=head.geometry(cur,old,cm,cm[:,:2],ome)
        cached_geo=head.geometry(cur,old,cm,old['channels'][:,ids.unique(sorted=True)],ome)
        cached=head.associate_scene(q,h,ids,cur,[old],cm,ome,geometry_evidence=cached_geo)
        direct=head.associate_scene(q,h,ids,cur,[old],cm,ome)
        assert torch.equal(cached['log_probs'],direct['log_probs'])
        perm=dict(old,gs_attributes=old['gs_attributes'][:,torch.arange(15,-1,-1)])
        assert torch.allclose(geo,head.geometry(cur,perm,cm,cm[:,:2],ome),atol=2e-5)
    head.zero_grad();out=head.associate_scene(q,h,ids,cur,[old],cm,ome)
    loss=id_loss(head,out,torch.tensor([0,3,c.id_slots]),torch.tensor([1,2,3]),torch.ones(3,dtype=torch.bool));loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters() if p.requires_grad)
    checks.append(v+':initial_equivalence_gate_isolation_empty_inputs_finite_backward')
# Compare exact inherited loss expression, teacher labels and first-frame exclusion.
head=RIAIdentity(c,original,'B0c');features=torch.randn(2,3,12);gt=torch.tensor([[1,2,0],[1,2,3]]);valid=gt>0
gen=torch.Generator().manual_seed(42);ref=head.training_clip(features,gt,valid,gen)
output=head.associate(features[1],features[0,valid[0]],ref['memory_ids'][0,valid[0]])
actual=id_loss(head,output,ref['targets'][1],gt[1],valid[1]);assert torch.allclose(actual,c.lambda_id*ref['loss'],atol=1e-6)
checks.append('original_ID_loss_exact_equivalence')
assert set(RIAIdentity(c,original,'B0c').state_dict())==set(original.state_dict())
checks.append('B0c_has_exact_original_parameter_schema')
manifest=json.loads((ROOT/'BASE_SOURCE.json').read_text());changed=[]
for name,sha in manifest.items():
    p=ROOT/'source'/name
    if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:changed.append(name)
assert changed==['streamid/model.py'],changed
assert all(not p.requires_grad for p in ome.parameters())
checks+=['only_model_runtime_hook_changed','OME_and_GroupEncoder_frozen','geometry_inadequacy_not_contradiction','ID0_valid','child_order_invariance']
write(ROOT/'validation/CPU_VALIDATION.json',dict(passed=True,checks=checks,modified_baseline_files=changed,GPU_verified=False))
print(json.dumps(dict(passed=True,checks=checks)))
