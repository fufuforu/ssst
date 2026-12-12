"""Predeclared budget admission rules; not an efficacy significance test."""
import math

def metric_admission(policy,baseline,candidate):
    reasons=[]
    if baseline.get('status')!='COMPLETED' or candidate.get('status')!='COMPLETED':raise ValueError('Incomplete metrics')
    if candidate.get('step')!=policy['required_step'] or candidate.get('windows')!=policy['required_windows']:raise ValueError('Wrong checkpoint or window count')
    if baseline.get('indices')!=candidate.get('indices'):raise ValueError('Evaluation windows changed')
    mode,scope=policy['scope'];b=baseline['by_rendering_mode'][mode][scope];c=candidate['by_rendering_mode'][mode][scope]
    for row in (b,c):
        for k in ('mIoU','T_mIoU','T_SR'):
            if row[k] is None or not math.isfinite(row[k]) or not 0<=row[k]<=1:raise ValueError('Invalid metric '+k)
    delta={k:c[k]-b[k] for k in ('mIoU','T_mIoU','T_SR')}
    threshold=policy['stop_if_both_mIoU_and_T_mIoU_drop_more_than']
    if delta['mIoU'] < -threshold and delta['T_mIoU'] < -threshold:reasons.append('Both mIoU and T-mIoU deteriorated beyond the predeclared budget threshold')
    def raw_recall(d):
        rows=d['reports'];denom=sum(r['identity']['counts']['GT_visible'] for r in rows)
        if not denom:raise ValueError('No GT objects in recall diagnostic')
        return sum(r['identity']['counts']['recalled50'] for r in rows)/denom
    rb,rc=raw_recall(baseline),raw_recall(candidate)
    if rc-rb < -policy['stop_if_kept_raw_mask_recall50_drops_more_than']:reasons.append('Kept-query raw mask recall deteriorated beyond the predeclared threshold')
    if any(r['identity']['counts']['duplicate_commits'] for r in candidate['reports']):reasons.append('Duplicate ID commit')
    return dict(admitted=not reasons,reasons=reasons,baseline={k:b[k] for k in delta},candidate={k:c[k] for k in delta},delta=delta,
        kept_query_raw_mask_recall=dict(baseline=rb,candidate=rc,delta=rc-rb))
