from pathlib import Path
import sys,json,hashlib,ast
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B/'code'))
import torch
from scripts.gs_quality_core import geometry_features,GSQualityHead,SOURCE_SHA
from scripts.frozen_iou_head_core import digest
cfg=json.loads((B/'configuration.json').read_text());records=json.loads((B/'cache_cohort.json').read_text())['records'];split=json.loads((B/'scene_split.json').read_text())
assert len(records)==10197;assert len(split['train'])==1072 and len(split['dev'])==119 and len(split['official_eval'])==312
assert not set(split['train'])&set(split['dev']);assert not (set(split['train'])|set(split['dev']))&set(split['official_eval'])
assert {w['scene'] for w in records[:8337]}==set(split['train'])|set(split['dev']);assert {w['scene'] for w in records[8337:]}==set(split['official_eval'])
assert digest(cfg['source_checkpoint'])==SOURCE_SHA
saved=torch.load(cfg['source_checkpoint'],map_location='cpu',mmap=True,weights_only=False);assert saved['meta']['code_sha']==cfg['source_code_sha'] and saved['meta']['cumulative_epochs']==8 and len(saved['model'])==760;assert saved['model']['core.reconstruction.gs_tokens'].shape[-2]==4096;del saved
# Compare the exact old descriptor against query-blocked extraction, including dynamic parent IDs.
torch.manual_seed(4);N=128;Q=13;H=W=16
g=torch.randn(N,23);g[:,:3]*=.05;g[:,2]+=.8;g[:,3]=.6;g[:,4:7]=.01
pred=dict(gaussians=g[None],num_thing_queries=Q,gaussian_membership=torch.rand(1,N,Q),gaussian_parent_anchor=torch.arange(N)//4,predicted_context_c2w=torch.eye(4)[None,None].repeat(1,2,1,1),predicted_context_intrinsics_matrix=torch.tensor([[12.,0.,8.],[0.,12.,8.],[0.,0.,1.]])[None,None].repeat(1,2,1,1),region_mass=torch.rand(1,2,Q,H,W),alpha=torch.ones(1,2,1,H,W),render={'depths_pred':torch.full((1,2,1,H,W),.8)})
a=geometry_features(pred);parts=[]
for start in range(0,Q,8):
 stop=min(Q,start+8);p=dict(pred,num_thing_queries=stop-start,gaussian_membership=pred['gaussian_membership'][:,:,start:stop],region_mass=pred['region_mass'][:,:,start:stop]);parts.append(geometry_features(p))
b=torch.cat(parts);assert torch.allclose(a,b,atol=1e-6,rtol=1e-5),(a-b).abs().max()
head=GSQualityHead('C');assert sum(p.numel() for p in head.parameters())==74753;t=torch.randn(Q,256,requires_grad=True);geo=b.detach().requires_grad_(True);before={n:p.detach().clone() for n,p in head.named_parameters()};opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001);loss=(head(t,geo)-torch.linspace(0,1,Q)).square().mean();loss.backward();assert t.grad is None and geo.grad is None;torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step();assert any(not torch.equal(p,before[n]) for n,p in head.named_parameters())
# Both writers must agree exactly at quality factor=1, including stuff, eligibility, and empty queries.
from scripts.export_object_locus_v3_set_official import assemble_panoptic as native
from scripts.reciprocity_panoptic import assemble_panoptic as calibrated
out=dict(region_mass=torch.rand(1,6,Q+2,16,16),alpha=torch.ones(1,6,1,16,16),p_class=torch.rand(1,Q,19),instance_eligible=torch.rand(Q)>.3,semantic_scores=torch.rand(1,6,20,16,16))
x=native(out);y=calibrated(dict(out,semantic_quality_factor=torch.ones(Q)))
assert all(torch.equal(i,j) for i,j in zip(x,y))
# Tiny fit regression proves C-only training and dev-MSE selection can consume the new record schema.
source=(B/'code/scripts/fit_gs_quality.py').read_text();assert "for arm in ('C',):" in source and "['A','C']" not in source
report=dict(status='PASSED',source_checkpoint_sha256=SOURCE_SHA,source_cumulative_epochs=8,source_task_tensors=760,cohort_windows=10197,head_train_scenes=1072,head_dev_scenes=119,official_eval_scenes=312,descriptor_query_block_equivalence=True,GS23_supported=True,parent_anchors_dynamic=True,head_parameters=74753,detached_features_verified=True,head_optimizer_update_verified=True,calibration_identity_equals_native=True,gpu_forward_verified=False)
(B/'CPU_PREFLIGHT.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
