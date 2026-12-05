"""Deterministic, capacity-aware superpoint allocation; selection has explicit provenance."""
import torch


@torch.no_grad()
def fps(points, count):
    if not len(points) or count < 1:
        raise ValueError('Nonempty points and positive budget required')
    count = min(count, len(points))
    distance = points.new_full((len(points),), torch.inf)
    far = (points-points.mean(0)).square().sum(-1).argmax()
    chosen = []
    for _ in range(count):
        chosen.append(far)
        distance = torch.minimum(distance, (points-points[far]).square().sum(-1))
        distance[torch.stack(chosen)] = -1
        far = distance.argmax()
    return torch.stack(chosen)


@torch.no_grad()
def apportion(counts, budget):
    """One each, capped sqrt(count) largest remainders; duplicate only after exhaustion."""
    if counts.ndim != 1 or not len(counts) or (counts < 1).any() or budget < len(counts):
        raise ValueError('Invalid positive counts/budget')
    result = torch.ones_like(counts)
    unique_budget = min(budget, int(counts.sum()))
    while int(result.sum()) < unique_budget:
        remaining = unique_budget-int(result.sum())
        capacity = counts-result
        weights = counts.double().sqrt()*(capacity > 0)
        quotas = remaining*weights/weights.sum()
        extra = torch.minimum(quotas.floor().long(), capacity)
        result += extra
        remaining = unique_budget-int(result.sum())
        if remaining:
            order = torch.argsort(quotas-quotas.floor(), descending=True, stable=True)
            eligible = order[result[order] < counts[order]]
            result[eligible[:remaining]] += 1
    if budget > unique_budget:
        # All distinct points have already been used; deterministic repeated anchors.
        remaining = budget-unique_budget
        quotas = remaining*counts.double().sqrt()/counts.double().sqrt().sum()
        extra = quotas.floor().long()
        order = torch.argsort(quotas-quotas.floor(), descending=True, stable=True)
        extra[order[:remaining-int(extra.sum())]] += 1
        result += extra
    assert int(result.sum()) == budget
    return result


@torch.no_grad()
def allocate(points, labels, budget=1024, neighbors=16):
    if points.ndim != 2 or points.shape[-1] != 3 or not len(points) or not torch.isfinite(points).all():
        raise ValueError('Finite nonempty XYZ required; empty geometry fails explicitly')
    if labels.shape != (len(points),) or labels.dtype != torch.long or (labels < 0).any():
        raise ValueError('Nonnegative int64 point-to-superpoint IDs required')
    if budget < 1 or neighbors < 1:raise ValueError('Positive budgets required')
    source_labels, ids = labels.unique(sorted=True, return_inverse=True)
    groups = [torch.where(ids == m)[0] for m in range(len(source_labels))]
    # The upstream pipeline already label-voxel deduplicates; remove exact duplicates too.
    for m, group in enumerate(groups):
        _, inverse = torch.unique(points[group], dim=0, return_inverse=True)
        first = torch.full((int(inverse.max())+1,), len(group), device=points.device, dtype=torch.long)
        first.scatter_reduce_(0, inverse, torch.arange(len(group), device=points.device), reduce='amin')
        groups[m] = group[first.sort().values]
    centers = torch.stack([points[g].mean(0) for g in groups])
    uncovered = []
    if len(groups) > budget:
        # Spatially diverse deterministic budget selection; no cross-depth merging.
        # Official max_superpoints=512 makes this a standalone boundary fallback.
        selected = fps(centers, budget).sort().values
        uncovered = sorted(set(range(len(groups)))-set(selected.tolist()))
    else:selected = torch.arange(len(groups), device=points.device)
    counts = torch.tensor([len(groups[m]) for m in selected], device=points.device)
    allocation = apportion(counts, budget)
    anchors=[]; ownership=[]; support=[]; masks=[]
    for m, n in zip(selected.tolist(), allocation.tolist()):
        group = groups[m]; order = fps(points[group], min(n,len(group)))
        order = order.repeat((n+len(order)-1)//len(order))[:n]
        ix = group[order];anchors.append(ix)
        ownership.append(torch.full((n,), m, dtype=torch.long, device=points.device))
        near = torch.cdist(points[ix], points[group]).argsort(dim=-1, stable=True)[:, :neighbors]
        mask = torch.ones_like(near, dtype=torch.bool)
        if near.shape[1] < neighbors:
            pad = neighbors-near.shape[1]
            near = torch.cat((near, near[:, :1].expand(-1,pad)), -1)
            mask = torch.cat((mask, torch.zeros((n,pad),device=points.device,dtype=torch.bool)), -1)
        support.append(group[near]);masks.append(mask)
    indices=torch.cat(anchors);owner=torch.cat(ownership)
    return dict(indices=indices,owner=owner,source_labels=source_labels,centers=centers,
        selected=selected,allocation=allocation,counts=counts,support=torch.cat(support),support_mask=torch.cat(masks),
        diagnostics=dict(superpoints=len(groups),point_counts=[len(g) for g in groups],allocation=allocation.tolist(),
            merged=0,uncovered_superpoint_ids=source_labels[uncovered].tolist(),
            uncovered_points=sum(len(groups[m]) for m in uncovered),
            repeated_anchor_fraction=1-float(indices.unique().numel())/budget,invalid_anchor_fraction=0.))
