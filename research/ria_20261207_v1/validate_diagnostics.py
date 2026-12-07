import torch
from ria_common import ROOT,write
from ria_diagnostics import measure
rows=[dict(gt=torch.tensor([1,2]),reliable=torch.tensor([True,True]),seen={1,2}),
      dict(gt=torch.tensor([1,2,3,0]),reliable=torch.tensor([True,True,True,False]),seen={1,2,3})]
p0=dict(ids=torch.tensor([0,1]),words=torch.tensor([],dtype=torch.long),old_prob=torch.zeros(2,0),p_new=torch.ones(2),gate_threshold=.2)
p1=dict(ids=torch.tensor([0,2,3,4]),words=torch.tensor([0,1]),old_prob=torch.tensor([[.9,.1],[.1,.9],[.5,.5],[.5,.5]]),p_new=torch.tensor([.1,.9,.9,.9]),gate_threshold=.2)
r=measure(rows,[p0,p1],256)
assert r['existing_count']==2 and r['existing_correct']==1 and r['ranking_top1']==2
assert r['gate_true_new']==1 and r['gate_pred_new']==2 and r['gate_new_tp']==1 and r['false_new_with_candidate']==1
assert r['unknown_current']==1 and r['false_merge']==0
p1['ids'][1]=0;p1['p_new'][1]=.1;p1['old_prob'][1]=torch.tensor([.6,.4])
r=measure(rows,[p0,p1],256);assert r['conflict_groups']==1 and r['conflict_losers']==1 and r['conflict_different_gt']==1 and r['false_merge']==1
write(ROOT/'validation/DIAGNOSTIC_VALIDATION.json',dict(passed=True,hand_checked_existing_NEW_precision_recall=True,ID0=True,unknown_exclusion=True,conflict_source=True,wrong_merge=True))
print('DIAGNOSTICS PASSED')
