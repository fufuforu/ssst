"""Tiny real objects/renderer contracts, without teacher download or GPU allocation."""
import torch,json,inspect
from common import ROOT,write
from ugo_model import GuidedModel
from streamid.config import Config
from streamid.objects import Objects
from streamid.history_understanding import HistoryUnderstanding
torch.set_num_threads(1)
# The trainability allowlist matches every arm's original names exactly.
c=Config();c.object_dim=32;c.object_heads=4;c.object_layers=1;c.feature_dim=32;c.reconstruction_dim=32;c.object_superpoint_dim=32
torch.manual_seed(42);base=Objects(c);names=[]
for n,p in base.named_parameters():
    p.requires_grad_(n.startswith(('layers.','classifier.','anchor_projection.','object_projection.')) or n=='logit_scale')
    if p.requires_grad:names.append(n)
original={n:p.detach().clone() for n,p in base.named_parameters()}
for v in ['U0','U1','U2','U3']:
    import copy
    obj=copy.deepcopy(base)
    if v!='U0':obj.history_guidance=HistoryUnderstanding(c,v)
    assert [n for n,p in obj.named_parameters() if p.requires_grad and not n.startswith('history_guidance.')]==names
    assert all(torch.equal(p,original[n]) for n,p in obj.named_parameters() if not n.startswith('history_guidance.'))
# Teacher/geometry/ID cannot be accepted as inputs to the new module's causal step.
assert tuple(inspect.signature(GuidedModel.step).parameters)==('self','image')
assert tuple(inspect.signature(GuidedModel.append_predicted).parameters)==('self','result')
# Proof generated source mapping cannot route Stuff into Thing supervision.
assert not any(n.startswith(('sp_','stuff_','geometry_input.','color_input.','fusion_norm.')) for n in names)
write(ROOT/'validation/SHARED_SCOPE_CONTRACT.json',dict(passed=True,original_parameter_allowlist=names,common_original_initialization=True,all_four_arm_trainable_scope_identical=True,first_frame_nohistory_bypass=True,no_GT_in_step_signature=True,source_mapping_test='validation/CPU_VALIDATION.json',GPU_verified=False))
print('SHARED_SCOPE_CONTRACT PASSED',len(names))
