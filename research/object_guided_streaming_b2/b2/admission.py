# SPDX-License-Identifier: Apache-2.0
"""Detached object-restricted CPU KD-tree search; never allocates NxM distances."""
import numpy as np
import torch
from scipy.spatial import cKDTree


def rotation_matrix(q):
    q = torch.nn.functional.normalize(q.float(), dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)), -1).reshape(-1,3,3)


class ObjectGuidedAdmission:
    def __init__(self, config):
        self.c = config

    @torch.no_grad()
    def __call__(self, candidate, historical, candidate_membership, history_membership,
                 candidate_to_persistent, candidate_kind, contribution, children=16, update=0):
        with torch.autocast(candidate.device.type,enabled=False):
            return self._estimate(candidate,historical,candidate_membership,history_membership,
                                  candidate_to_persistent,candidate_kind,contribution,children,update)

    def _estimate(self, candidate, historical, candidate_membership, history_membership,
                 candidate_to_persistent, candidate_kind, contribution, children=16, update=0):
        c = self.c
        g = candidate.detach()[0].float()
        n = len(g)
        if n % children:
            raise ValueError('Gaussian parent grouping is incomplete')
        device = g.device
        if historical is None:
            keep = torch.ones(n//children,device=device,dtype=torch.bool)
            return keep, dict(novelty=g.new_ones(n),token_novelty=g.new_ones(n//children),
                              contribution=contribution.detach().flatten(),redundant_ratio=0.,
                              distance=g.new_empty(0),kind=torch.full((n,),3,device=device,dtype=torch.long))
        hist = historical.detach()[0].float()
        cm = candidate_membership.detach()[0].float()
        hm = history_membership.detach()[0].float()
        values, slots = cm.max(-1)
        top = cm.topk(min(2,cm.shape[-1]),dim=-1).values
        reliable = (values >= c.association_min) & ((top[:,0]-top[:,-1]) >= c.association_margin)
        qcount = len(candidate_to_persistent)
        thing = reliable & (slots < qcount)
        kinds = torch.full((n,),3,device=device,dtype=torch.long) # uncertain
        kinds[reliable & (slots>=qcount)] = 2 # stuff
        kinds[thing] = candidate_kind[slots[thing]]
        # Only reliable existing-object Gaussians use restricted historical sets.
        groups = torch.full((n,),-1,device=device,dtype=torch.long)
        existing = thing & (kinds==0)
        groups[existing] = candidate_to_persistent[slots[existing]]
        valid_h = torch.isfinite(hist).all(-1) & (hist[:,3]>=c.opacity_min)
        xyz_cpu = hist[:,:3].cpu().numpy()
        normalized = g.new_full((n,),float('inf'))
        raw_distance = g.new_full((n,),float('inf'))
        hrotation = rotation_matrix(hist[:,7:11])
        cscale = g[:,4:7].clamp(c.scale_min,c.scale_max)
        hscale = hist[:,4:7].clamp(c.scale_min,c.scale_max)
        hcov = hrotation@torch.diag_embed(hscale.square())@hrotation.transpose(-1,-2)
        # One global tree plus trees for matched objects, reused for all query chunks.
        for group in groups.unique().tolist():
            mask = valid_h.clone()
            if group>=0:
                if group>=hm.shape[-1]-2:
                    raise ValueError('Persistent object index out of range')
                winner=hm.argmax(-1)
                mask &= (winner==group) & (hm[:,group]>=c.association_min)
            indices = mask.nonzero().flatten()
            queries = (groups==group).nonzero().flatten()
            if not len(indices) or not len(queries):
                continue
            tree = cKDTree(xyz_cpu[indices.cpu().numpy()])
            k = min(c.neighbors,len(indices))
            for ids in queries.split(c.query_chunk):
                dist, near = tree.query(g[ids,:3].cpu().numpy(),k=k,workers=1)
                near=np.asarray(near).reshape(len(ids),k)
                neighbors=indices[torch.as_tensor(near,device=device)]
                delta=g[ids,None,:3]-hist[neighbors,:3]
                # Combined support accounts for anisotropic historical covariance
                # and conservatively bounded candidate scale. Huge scales cannot
                # cover the entire scene after explicit configuration clipping.
                cov=hcov[neighbors]+torch.diag_embed(cscale[ids].square())[:,None]
                score=torch.linalg.solve(cov,delta[...,None]).squeeze(-1)
                distance=(delta*score).sum(-1).clamp_min(0).sqrt()
                normalized[ids]=distance.amin(-1)
                raw_distance[ids]=torch.as_tensor(np.asarray(dist).reshape(len(ids),k),device=device,dtype=g.dtype).amin(-1)
        if c.distance_threshold<=c.fully_covered_distance:
            raise ValueError('Novelty outer distance must exceed fully-covered distance')
        novelty=((normalized-c.fully_covered_distance)/(c.distance_threshold-c.fully_covered_distance)).clamp(0,1)
        finite=torch.isfinite(g).all(-1)
        weight=contribution.detach().flatten().float().clamp_min(0)
        effective=finite & (g[:,3]>=c.opacity_min) & (weight>=c.contribution_min)
        weight=weight*effective
        score=novelty.reshape(-1,children)
        weights=weight.reshape(-1,children)
        aggregate=(score*weights).sum(-1)/weights.sum(-1).clamp_min(1e-12)
        threshold=g.new_full((len(aggregate),),c.token_novelty_threshold)
        # New-object priority affects the threshold; global geometric overlap is
        # still checked. Birth never implies unconditional token acceptance.
        new_fraction=((kinds==1).reshape(-1,children)*weights).sum(-1)/weights.sum(-1).clamp_min(1e-12)
        threshold*=1-new_fraction*(1-c.new_object_threshold_multiplier)
        if update<c.conservative_updates:
            threshold*=c.conservative_threshold_multiplier
        protect=((score>=c.token_peak_threshold)&(weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)>=c.peak_contribution_fraction)).any(-1)
        keep=((aggregate>=threshold)|protect)&(weights.sum(-1)>0)
        stats=dict(novelty=novelty,token_novelty=aggregate,contribution=weight,
                   redundant_ratio=float(((novelty<=0)&effective).sum()/effective.sum().clamp_min(1)),
                   distance=raw_distance[torch.isfinite(raw_distance)],kind=kinds,
                   normalized_distance=normalized[torch.isfinite(normalized)])
        return keep,stats
