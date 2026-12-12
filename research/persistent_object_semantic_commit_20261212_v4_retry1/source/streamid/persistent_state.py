"""Prediction-only persistent states. GT ownership lives exclusively in losses."""
from dataclasses import dataclass
import os
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS=('P1a','P1b','P2a','P2b')

@dataclass
class ObjectState:
    object_id:int
    query:torch.Tensor
    center:torch.Tensor
    class_probs:torch.Tensor
    confidence:float
    last_seen:int

class PersistentObjectMemory:
    def __init__(self):self.states={};self.last_commit_time={}
    def clear(self):self.states.clear();self.last_commit_time.clear()
    def ordered(self,device):
        rows=[self.states[k] for k in sorted(self.states)]
        if not rows:return (),None,None
        return tuple(x.object_id for x in rows),torch.stack([x.query for x in rows]).to(device),torch.stack([x.center for x in rows]).to(device)
    def commit(self,object_id,query,center,class_probs,confidence,time,observed):
        if not observed:return
        word=int(object_id)
        if word<0:raise ValueError('Invalid persistent ID')
        if self.last_commit_time.get(word)==int(time):raise ValueError('Duplicate same-frame persistent update')
        if not all(torch.isfinite(x).all() for x in (query,center,class_probs)):raise FloatingPointError('Nonfinite state')
        # Decoder/updater already performs fusion. A second normalized EMA would
        # change scale and frozen classifier/Explicit-ID calibration.
        self.states[word]=ObjectState(word,query.detach().float().clone(),center.detach().float().clone(),class_probs.detach().float().clone(),float(confidence),int(time))
        self.last_commit_time[word]=int(time)

class PersistentStateUpdater(nn.Module):
    def __init__(self,dim,variant):
        super().__init__()
        if variant not in VARIANTS:raise ValueError(variant)
        self.variant=variant;h=256
        # Identical architecture/seed for a/b and P1/P2. No class-logit mixing.
        self.state=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,h))
        self.decoded=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,h))
        self.spatial=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,h))
        self.gate=nn.Sequential(nn.Linear(3*h+2,h),nn.GELU(),nn.Linear(h,1))
        self.delta=nn.Sequential(nn.Linear(3*h,h),nn.GELU(),nn.Linear(h,dim))
        nn.init.constant_(self.gate[-1].bias,-1.5)
        nn.init.normal_(self.delta[-1].weight,std=1e-3);nn.init.zeros_(self.delta[-1].bias)
        self.memory=PersistentObjectMemory();self.prior_control='valid'
    def clear(self):self.memory.clear()
    def forward(self,previous,decoded,spatial,observation_confidence,prior_reliability):
        a=self.state(previous.float());b=self.decoded(decoded.float());z=self.spatial(spatial.float())
        aux=torch.stack((observation_confidence.float(),prior_reliability.float()),-1)
        gate=self.gate(torch.cat((a,b,z,aux),-1)).sigmoid()*observation_confidence.float().clamp(0,1)[:,None]
        return previous.float()+gate*self.delta(torch.cat((a,b,z),-1))

    @torch.no_grad()
    def project_scene(self, records, geometry, ome, renderer, reconstruction, children, id_slots, image_size, backbone_size, radius_floor):
        if (not self.variant.startswith("P2") or self.prior_control == "off") or not records or not self.memory.states:
            return None
        from streamid.ome import decode_records

        scene = decode_records(reconstruction, records, children)
        k = geometry["intrinsics"].clone()
        k[..., :2, :] *= image_size / backbone_size
        rendered = renderer(scene["gaussians"], scene["channels"], geometry["c2w"], k)
        masks = rendered["masks"][0, 0, :id_slots].float()
        alpha = rendered["alpha"][0, 0, 0].float().clamp(0, 1)
        target_depth = F.interpolate(
            geometry["depth"][0, 0].permute(2, 0, 1)[None].float(),
            size=alpha.shape, mode="bilinear", align_corners=False)[0, 0]
        rendered_depth = rendered["depth"][0, 0, 0].float()
        rgb = F.interpolate(geometry["input_rgb"][0, 0][None].float(),
                            size=alpha.shape, mode="bilinear", align_corners=False)[0]
        color_error = (rendered["rgb"][0, 0].float() - rgb).abs().mean(0)
        confidence = F.interpolate(
            geometry["confidence"][0, 0][None, None].float(),
            size=alpha.shape, mode="bilinear", align_corners=False)[0, 0]
        confidence = confidence/(confidence+confidence.median().clamp_min(1e-6))
        valid = ((target_depth > 0) & (rendered_depth > 0)
                 & torch.isfinite(target_depth) & torch.isfinite(rendered_depth))
        depth_error = (target_depth.clamp_min(1e-5).log()
                       - rendered_depth.clamp_min(1e-5).log()).abs()
        reliability = alpha*torch.exp(-depth_error/.3)*torch.exp(-color_error/.3)*confidence
        reliability = torch.where(valid, reliability, torch.zeros_like(reliability))
        ids = tuple(sorted(self.memory.states))
        rows = torch.tensor(ids, device=masks.device, dtype=torch.long)
        if self.prior_control == "shuffle" and len(ids) > 1:
            # Causal falsification control: preserve state vectors and compute,
            # permute only the mapping from persistent state to rendered mask.
            rows = rows.roll(1)
        soft = masks[rows]*reliability[None]
        visible = (soft > .05).flatten(1).sum(-1) >= 16
        object_confidence = []
        for i in range(len(ids)):
            weight = masks[rows[i]].clamp(0, 1)
            object_confidence.append((weight*reliability).sum()/weight.sum().clamp_min(1))
        return dict(ids=ids, masks=masks[rows], soft=soft, reliability=reliability,
                    visible=visible, object_confidence=torch.stack(object_confidence))


def one_to_one_state_matches(scores,accepted):
    """Masked score competition, no Hungarian; invalid pairs never compete."""
    if scores.ndim!=2 or accepted.shape!=scores.shape:raise ValueError('Expected identical [Q,S] shapes')
    allowed=accepted.bool()&torch.isfinite(scores);result={};used=set()
    ranked=scores.detach().float().masked_fill(~allowed,-torch.inf).flatten().argsort(descending=True,stable=True)
    for flat in ranked.tolist():
        q,s=divmod(flat,scores.shape[1])
        if not bool(allowed[q,s]):break
        if q not in result and s not in used:result[q]=s;used.add(s)
    return result

# Kept only for compatibility with the untouched P0 module's imports. P3 is disabled.
def blend_incremental_membership(current,state_query_indices,prior,reliability):
    raise RuntimeError('P3 is deliberately disabled in this experiment')

@torch.no_grad()
def observation_routes(identity,features,history,words,classes,membership,valid,spatial=None):
    """Explicit-ID top-1 + NEW gate. No alternative ID for losing candidates.

    Multiple b-observations may support one ID only if they agree with its
    strongest observation in current mask space and predicted class. Disjoint
    contenders remain discovery candidates; they are never blindly averaged.
    """
    n=len(features);device=features.device
    output=identity.associate(features,history,words)
    if output['old_prob'].shape!=(n,len(words)) or output['p_new'].shape!=(n,):raise ValueError('Explicit-ID candidate/history dimensions disagree')
    if not torch.equal(output['words'],words):raise ValueError('ID columns must match the supplied sorted persistent words')
    if valid.shape!=(n,) or membership.shape[1]!=n:raise ValueError('Candidate validity or Membership shape mismatch')
    scores=(1-output['p_new'])[:,None]*output['old_prob']
    if spatial is not None and spatial.numel():
        # Soft prior only, cannot veto NEW or validity decisions.
        if spatial.shape!=scores.shape:raise ValueError('Spatial prior must be [observations,history words]')
        scores=scores*(1+.5*spatial.clamp(0,1))
    proposals=torch.full((n,),-1,device=device,dtype=torch.long)
    confidence=features.new_zeros(n,dtype=torch.float32);groups={};rejected=[]
    if len(words):
        confidence,column=scores.max(-1)
        accept=valid&(output['p_new']<=identity.threshold)&torch.isfinite(scores).all(-1)
        proposals[accept]=column[accept]
        binary=membership.T>=.5
        for s in proposals[proposals>=0].unique().tolist():
            candidates=(proposals==s).nonzero().flatten()
            ranked=candidates[confidence[candidates].argsort(descending=True,stable=True)]
            seed=int(ranked[0]);group=[seed]
            for q in ranked[1:].tolist():
                inter=(binary[q]&binary[seed]).sum();union=(binary[q]|binary[seed]).sum().clamp_min(1)
                agree=int(classes[q])==int(classes[seed]) and float(inter/union)>=.3
                if agree:group.append(q)
                else:proposals[q]=-1;rejected.append(q)
            groups[s]=group
    return dict(groups=groups,proposal=proposals,confidence=confidence,output=output,rejected=rejected)

@torch.no_grad()
def discover_candidates(classes,membership,valid,exclude,iou_threshold=.7,confidence=None):
    """Class-aware current-observation dedup before NEW-state initialization."""
    candidate=valid.clone()
    if exclude:candidate[list(exclude)]=False
    qs=candidate.nonzero().flatten();chosen=[];binary=membership.T>=.5
    if confidence is not None:qs=qs[confidence[qs].argsort(descending=True,stable=True)]
    for q in qs.tolist():
        duplicate=False
        for j in chosen:
            inter=(binary[q]&binary[j]).sum();union=(binary[q]|binary[j]).sum().clamp_min(1)
            if int(classes[q])==int(classes[j]) and float(inter/union)>iou_threshold:duplicate=True;break
        if not duplicate:chosen.append(q)
    return chosen
