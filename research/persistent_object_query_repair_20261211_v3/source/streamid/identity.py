"""MOTIP's actual in-context decoder, teacher-forced clips and persistent runtime.

Dictionary IDs are scene-local words, not query indices or dataset instance IDs.
The decoder has no geometric matching, contrastive loss or reconstruction writes.
"""
from dataclasses import dataclass,field
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from .vendor.motip.id_decoder import IDDecoder
from .vendor.motip.trajectory_modeling import TrajectoryModeling


def teacher_labels(gt_ids, valid, slots, generator=None):
    """[T,Q] matched Thing IDs. A single random scene-ID -> word map per clip."""
    ids=torch.unique(gt_ids[valid])
    if (ids<=0).any(): raise ValueError('Only positive scene-level Thing IDs enter ID training')
    if len(ids)>slots: raise ValueError('Clip exceeds dictionary; increase id_slots')
    words=torch.randperm(slots,generator=generator,device='cpu')[:len(ids)].tolist()
    mapping=dict(zip(ids.tolist(),words))
    memory=torch.full_like(gt_ids,slots)
    target=torch.full_like(gt_ids,slots)
    seen=set()
    for t in range(len(gt_ids)):
        now=[]
        for q in valid[t].nonzero().flatten().tolist():
            raw=int(gt_ids[t,q]); word=mapping[raw]
            memory[t,q]=word
            target[t,q]=word if raw in seen else slots
            now.append(raw)
        seen.update(now)
    return memory,target,mapping


class Identity(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c
        self.input_projection=nn.Sequential(nn.LayerNorm(c.object_dim),nn.Linear(c.object_dim,c.id_feature_dim))
        self.trajectory=TrajectoryModeling(c.id_feature_dim,4,c.id_feature_dim)
        self.decoder=IDDecoder(feature_dim=c.id_feature_dim,id_dim=c.id_dim,ffn_dim_ratio=4,
            num_layers=c.id_layers,head_dim=c.id_head_dim,num_id_vocabulary=c.id_slots,
            rel_pe_length=c.id_relative_time_length,use_aux_loss=False,use_shared_aux_head=True)

    def forward(self,unknown,unknown_times,unknown_valid,history,history_times,history_ids,history_valid):
        """B=1 scene, tensors [T,Q,D]/[T,Q]. Times may exceed training clip length."""
        slots=self.c.id_slots
        t,q,d=unknown.shape
        logits=unknown.new_full((t,q,slots+1),-1e4)
        logits[...,-1]=0
        if not bool(unknown_valid.any()) or not bool(history_valid.any()):
            return logits + sum(p.sum()*0 for p in self.parameters())
        if ((history_ids[history_valid]<0)|(history_ids[history_valid]>=slots)).any():
            raise ValueError('Invalid dictionary word in memory')
        # First frame (and any empty prefix) bypasses cross attention entirely.
        prior=((history_times.flatten()[None,:]<unknown_times[:,0,None]) & history_valid.flatten()[None,:]).any(-1)
        selected=prior.nonzero().flatten()
        if len(selected)==0: return logits + sum(p.sum()*0 for p in self.parameters())
        unknown=self.input_projection(unknown)
        history=self.input_projection(history)
        unknown=unknown[selected]; times=unknown_times[selected]; valid=unknown_valid[selected]
        safe_ids=history_ids.masked_fill(~history_valid,slots)
        info=dict(trajectory_features=history[None,None],trajectory_id_labels=safe_ids[None,None],
            trajectory_times=history_times[None,None],trajectory_masks=(~history_valid)[None,None],
            unknown_features=unknown[None,None],unknown_times=times[None,None],unknown_masks=(~valid)[None,None])
        # TrajectoryModeling is pointwise over records, so no future-label mixing.
        info=self.trajectory(info)
        result,_,_=self.decoder(info,use_decoder_checkpoint=self.c.checkpoint_blocks and self.training)
        result=result[0,0]
        # Constrain output vocabulary to words already present at that time plus NEW.
        allowed=torch.zeros((len(selected),slots+1),device=result.device,dtype=torch.bool)
        allowed[:,-1]=True
        for row in range(len(selected)):
            mask=history_valid & (history_times<times[row,0])
            allowed[row,history_ids[mask].unique()]=True
        result=result.masked_fill(~allowed[:,None,:],-1e4)
        # Autocast can produce BF16 decoder output from FP32 object features.
        # index_copy requires identical source/buffer dtypes; the differentiable
        # cast preserves the buffer's public dtype and all decoder gradients.
        return logits.index_copy(0,selected,result.to(dtype=logits.dtype))

    def training_clip(self,features,gt_ids,valid,generator=None):
        if features.shape[:2]!=gt_ids.shape or valid.shape!=gt_ids.shape:
            raise ValueError('Expected matched [T,Q] IDs and [T,Q,D] features')
        memory,target,mapping=teacher_labels(gt_ids,valid,self.c.id_slots,generator)
        times=torch.arange(len(features),device=features.device)[:,None].expand_as(gt_ids)
        logits=self(features,times,valid,features,times,memory,valid)
        eligible=valid.clone();eligible[0]=False  # official IDCriterion's first-frame exclusion
        loss=F.cross_entropy(logits[eligible],target[eligible]) if eligible.any() else logits.sum()*0
        return dict(logits=logits,loss=loss,targets=target,memory_ids=memory,mapping=mapping,eligible=eligible)


def assign_words(logits,used,slots,threshold=.1):
    """MOTIP Hungarian protocol: existing words + repeatable NEW columns.

    Unlike the MOT tracker, scene words are never recycled. Overflow raises
    explicitly before any state is changed; callers may increase capacity.
    """
    n=len(logits)
    if n==0: return torch.empty(0,device=logits.device,dtype=torch.long)
    scores=logits.softmax(-1)
    existing=sorted(used)
    old=scores[:,existing].clone()
    old[old<threshold]=-1
    matrix=torch.cat((old,scores[:,-1:].expand(-1,n)),-1)
    rows,cols=linear_sum_assignment((1-matrix).detach().cpu().numpy())
    result=torch.full((n,),slots,device=logits.device,dtype=torch.long)
    for r,col in zip(rows,cols):
        if col<len(existing): result[r]=existing[col]
    free=[i for i in range(slots) if i not in used]
    newborn=(result==slots).nonzero().flatten()
    if len(newborn)>len(free): raise OverflowError('Scene ID dictionary exhausted; no identity was recycled')
    if len(newborn): result[newborn]=torch.tensor(free[:len(newborn)],device=result.device)
    return result


@dataclass
class ObjectMemory:
    features:list=field(default_factory=list)
    ids:list=field(default_factory=list)
    valid:list=field(default_factory=list)
    times:list=field(default_factory=list)
    classes:list=field(default_factory=list)
    confidence:list=field(default_factory=list)
    class_votes:dict=field(default_factory=dict)
    class_weights:dict=field(default_factory=dict)
    used:set=field(default_factory=set)

    def tensors(self):
        # Per-frame superpoint count can differ during streaming. Padding
        # history only, with valid=False, never creates identity observations.
        width=max(len(x) for x in self.features)
        features=torch.stack([F.pad(x,(0,0,0,width-len(x))) for x in self.features])
        times=torch.stack([F.pad(x,(0,width-len(x))) for x in self.times])
        ids=torch.stack([F.pad(x,(0,width-len(x))) for x in self.ids])
        valid=torch.stack([F.pad(x,(0,width-len(x)),value=False) for x in self.valid])
        return features,times,ids,valid

    def append(self,features,ids,valid,classes,confidence,time):
        self.features.append(features.detach().clone())
        self.ids.append(ids.detach().clone());self.valid.append(valid.detach().clone())
        self.times.append(torch.full_like(ids,time));self.classes.append(classes.detach().clone())
        self.confidence.append(confidence.detach().clone())
        for q in valid.nonzero().flatten().tolist():
            word=int(ids[q]);self.used.add(word)
            vote=classes[q].detach()*confidence[q].detach()
            self.class_votes[word]=self.class_votes.get(word,torch.zeros_like(vote))+vote
            self.class_weights[word]=self.class_weights.get(word,confidence[q].new_zeros(()))+confidence[q].detach()

    def consensus(self,word):
        vote=self.class_votes[word]
        return vote/vote.sum().clamp_min(1e-8)

    def probabilities(self,word):
        # Preserve no-object mass for A2 class-probability competition scores.
        return self.class_votes[word]/self.class_weights[word].clamp_min(1e-8)
