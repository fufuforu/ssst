import json,statistics
import numpy as np
from .native import ROOT


def choose():
    rows=[]
    for variant in ['b2','v3','v4']:
        results=[]
        for seed in [42,43]:
            root=ROOT/'runs'/f'{variant}_seed{seed}'
            receipt=json.loads((root/'COMPLETE.json').read_text());assert receipt['status']=='PASSED' and receipt['updates']==128
            result=json.loads((root/'validation_128.json').read_text());results.append(result)
        total_checks=sum(r['streaming']['identity_checks'] for r in results)
        total_switches=sum(r['streaming']['id_switches'] for r in results)
        total_pred=sum(r['streaming']['discovery_pred'] for r in results)
        total_gt=sum(r['streaming']['discovery_gt'] for r in results)
        total_tp=sum(r['streaming']['discovery_tp'] for r in results)
        times=[]
        for seed in [42,43]:
            times.extend(json.loads(line)['seconds'] for line in (ROOT/'runs'/f'{variant}_seed{seed}'/'updates.jsonl').read_text().splitlines())
        row=dict(variant=variant,novel_PQ_mean=statistics.mean(r['novel']['panoptic_PQ'] for r in results),
            novel_PQ_seed_values=[r['novel']['panoptic_PQ'] for r in results],
            novel_AP50_mean=statistics.mean(r['novel']['AP50'] or 0 for r in results),
            current_PQ_mean=statistics.mean(r['current']['panoptic_PQ'] for r in results),
            object_coverage_mean=statistics.mean(r['streaming']['object_coverage'] for r in results),
            current_identity_checks=total_checks,identity_retention=1-total_switches/total_checks if total_checks else None,
            discovery_precision=total_tp/max(1,total_pred),discovery_recall=total_tp/max(1,total_gt),
            duplicate_birth_rate=sum(r['streaming']['duplicate_births'] for r in results)/max(1,total_pred),
            median_update_seconds=statistics.median(times),
            current_mIoU_mean=statistics.mean(r['current']['semantic_mIoU'] for r in results),
            novel_mIoU_mean=statistics.mean(r['novel']['semantic_mIoU'] for r in results),
            duplicate_births=sum(r['streaming']['duplicate_births'] for r in results),
            scene_novel_PQ={x['scene']:statistics.mean(r['scenes'][i]['scores']['novel']['panoptic_PQ'] for r in results)
                for i,x in enumerate(results[0]['scenes'])
                if all(r['scenes'][i]['scores'].get('novel',{}).get('panoptic_PQ') is not None for r in results)})
        rows.append(row)
    # Check matched initialization of all common heads within each seed.
    for seed in [42,43]:
        hashes=[json.loads((ROOT/'runs'/f'{v}_seed{seed}'/'INITIALIZATION.json').read_text())['common_heads_sha256'] for v in ['b2','v3','v4']]
        assert len(set(hashes))==1,'Common-head initialization differs between variants'
    ranked=sorted(rows,key=lambda r:(r['novel_PQ_mean'],r['novel_AP50_mean'],r['current_PQ_mean']),reverse=True)
    winner=ranked[0]['variant'];margin=ranked[0]['novel_PQ_mean']-ranked[1]['novel_PQ_mean']
    seed_order=[sorted(rows,key=lambda r:r['novel_PQ_seed_values'][i],reverse=True)[0]['variant'] for i in [0,1]]
    first,second=ranked[:2];scenes=sorted(set(first['scene_novel_PQ'])&set(second['scene_novel_PQ']));assert scenes,'No jointly measurable novel PQ scenes'
    differences=np.array([first['scene_novel_PQ'][s]-second['scene_novel_PQ'][s] for s in scenes])
    rng=np.random.default_rng(20261129)
    boots=differences[rng.integers(0,len(scenes),size=(2000,len(scenes)))].mean(1)
    interval=np.quantile(boots,[.025,.975]).tolist()
    confident=margin>=.01 and interval[0]>0 and all(v==winner for v in seed_order) and ranked[0]['object_coverage_mean']>0 and ranked[0]['novel_AP50_mean']>0
    result=dict(status='PASSED',candidate=winner,ranking=ranked,quality_ranking_confident=confident,
        interpretation='Short-screen candidate only; no claim about full training',margin=margin,seed_winners=seed_order,
        paired_scene_PQ_difference_95pct_bootstrap=interval,paired_scene_count=len(scenes),
        selection_rule='mean heldout novel PQ, then novel AP50, then current PQ; report both seeds and coverage',
        checkpoint=str(ROOT/'runs'/f'{winner}_seed42'/'understanding_128.pt'),
        next_action='two-update joint GPU preflight only; no formal training',formal_training_submitted=False)
    (ROOT/'reports/SELECTION.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':print(json.dumps(choose(),indent=2))
