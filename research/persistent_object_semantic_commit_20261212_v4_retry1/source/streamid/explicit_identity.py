"""Trainable explicit word transfer; GT words only in training_clip.

Runtime association and assignment inherit the implementation verified in89402.
Fresh projection matches baseline seed42; fresh gate starts at NEW prior0.1.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .explicit_runtime import RuntimeTransfer
from .identity import teacher_labels

class ExplicitIdentity(RuntimeTransfer):
    is_explicit=True
    def __init__(self,c,initial_projection):
        nn.Module.__init__(self);self.c=c;self.slots=c.id_slots;self.threshold=c.id_new_threshold
        # Preserve baseline RNG state after constructing the original modules.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261204)
            self.projection=nn.Sequential(nn.LayerNorm(c.object_dim),nn.Linear(c.object_dim,c.id_feature_dim))
            self.log_scale=nn.Parameter(torch.tensor(math.log(1/.07)))
            self.new_gate=nn.Sequential(nn.Linear(6,32),nn.GELU(),nn.Linear(32,1))
            nn.init.zeros_(self.new_gate[-1].weight);nn.init.constant_(self.new_gate[-1].bias,math.log(.1/.9))
        self.projection.load_state_dict(initial_projection,strict=True)

    def associate(self,unknown,history_features,history_ids):
        with torch.autocast(unknown.device.type,enabled=False):
            return super().associate(unknown.float(),history_features.float(),history_ids)

    def forward(self,unknown,unknown_times,unknown_valid,history,history_times,history_ids,history_valid):
        if unknown.shape[:2]!=unknown_valid.shape or history.shape[:2]!=history_valid.shape:
            raise ValueError('Expected matched feature/valid dimensions')
        rows=[]
        for t in range(len(unknown)):
            valid=history_valid & (history_times<unknown_times[t,0])
            rows.append(self.associate(unknown[t],history[valid],history_ids[valid])['log_probs'])
        # Empty history still participates consistently in distributed grad sync.
        zero=sum(p.sum()*0 for p in self.parameters())
        return torch.stack(rows)+zero

    def training_clip(self,features,gt_ids,valid,generator=None):
        if features.shape[:2]!=gt_ids.shape or valid.shape!=gt_ids.shape:
            raise ValueError('Expected [T,Q,D] and matched [T,Q] GT IDs/valid')
        memory,target,mapping=teacher_labels(gt_ids,valid,self.slots,generator)
        times=torch.arange(len(features),device=features.device)[:,None].expand_as(gt_ids)
        logits=self(features,times,valid,features,times,memory,valid)
        eligible=valid.clone();eligible[0]=False;zero=logits.sum()*0
        nll=F.nll_loss(logits[eligible],target[eligible]) if eligible.any() else zero
        old=eligible&(target!=self.slots);new=eligible&(target==self.slots)
        if old.any():
            conditional=logits[...,:self.slots].log_softmax(-1)
            per=-conditional[old].gather(1,target[old][:,None]).squeeze(-1)
            association=torch.stack([per[gt_ids[old]==raw].mean() for raw in gt_ids[old].unique()]).mean()
        else:association=zero
        # Balanced original gate supervision; no GT fed to free-running runtime.
        gate_logit=logits[...,-1]-torch.logsumexp(logits[...,:self.slots],-1)
        parts=[]
        if old.any():parts.append(F.binary_cross_entropy_with_logits(gate_logit[old],torch.zeros_like(gate_logit[old])))
        if new.any():parts.append(F.binary_cross_entropy_with_logits(gate_logit[new],torch.ones_like(gate_logit[new])))
        gate=torch.stack(parts).mean() if parts else zero
        loss=nll+self.c.id_association_weight*association+self.c.id_gate_weight*gate
        return dict(logits=logits,loss=loss,targets=target,memory_ids=memory,mapping=mapping,eligible=eligible,
            id_nll=nll,id_association=association,id_new_gate_bce=gate)
