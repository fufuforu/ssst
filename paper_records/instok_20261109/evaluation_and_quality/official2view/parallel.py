"""Disjoint export workers, then one validated full-dataset scoring input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import traceback

import evaluate as ev
from window_validation import validate_window


def check_records(records, pairs, expected):
    indices = [r['index'] for r in records]
    assert len(indices) == len(set(indices)), 'duplicate window'
    assert set(indices) == set(expected), 'missing or unexpected window'
    for r in records:
        p = pairs[r['index']]
        assert r['name'] == p['scan'] + '_context' + '_'.join(map(str, p['context_ids']))
        assert r['context_ids'] == p['context_ids']
        assert r['target_ids'] == p['target_ids']
        assert r['novel_ids'] == [v for v in p['target_ids'] if v not in p['context_ids']]
    assert len({r['name'] for r in records}) == len(records), 'duplicate output name'


def merge():
    ev.verify()
    plan=ev.read(ev.BASE/'SHARD_PLAN.json');pairs=ev.read(ev.BASE/'val_pair.json')
    records=[];located=[]
    for shard in plan['shards']:
        receipt=ev.read(ev.BASE/('SHARD_%02d_COMPLETE.json'%shard['shard']))
        assert receipt['status']=='PASSED'
        assert receipt['checkpoint_sha256']==ev.EXPECTED_WEIGHT
        assert receipt['protocol_sha256']==ev.sha(ev.BASE/'val_pair.json')
        assert receipt['plan_sha256']==ev.sha(ev.BASE/'SHARD_PLAN.json')
        assert receipt['shard']==shard['shard']
        assert receipt['parameter_updates']==0 and receipt['parameter_versions_unchanged']
        assert not receipt['optimizer_created'] and receipt['strict_task_state_keys']==1660
        source=ev.ARTIFACT/('shard_%02d'%shard['shard'])/'target6'
        assert receipt['output']==str(source) and receipt['windows']==len(shard['indices'])
        check_records(receipt['records'],pairs,shard['indices'])
        records.extend(receipt['records']);located.extend((r,source/r['name']) for r in receipt['records'])
    check_records(records,pairs,range(1860))
    assert len({p['scan'] for p in pairs})==312
    output=ev.ARTIFACT/'formal'/'target6';output.mkdir(parents=True,exist_ok=False)
    def link(item):
        r,source=item;validate_window(source,pairs[r['index']],r['index'])
        shutil.copytree(source,output/r['name'],copy_function=os.link)
        return r['index']
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sorted(pool.map(link,located))==list(range(1860))
    ev.write(ev.BASE/'EXPORT_COMPLETE.json',dict(status='PASSED',windows=1860,scenes=312,
        checkpoint_sha256=ev.EXPECTED_WEIGHT,protocol_sha256=ev.sha(ev.BASE/'val_pair.json'),
        strict_task_state_keys=1660,parameter_updates=0,parameter_versions_unchanged=True,
        optimizer_created=False,context_views=2,novel_views=4,target_views=6,
        renderer='unmodified official SplattingCUDA',output=str(output),
        records=sorted(records,key=lambda r:r['index']),shards=4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['smoke', 'shard', 'merge', 'score', 'summary'])
    args = parser.parse_args()
    tag = args.stage
    if tag == 'shard':
        tag += '_' + os.environ['SLURM_ARRAY_TASK_ID']
    try:
        if args.stage == 'smoke':
            ev.export(True)
        elif args.stage == 'shard':
            ev.export(False, int(os.environ['SLURM_ARRAY_TASK_ID']))
        elif args.stage == 'merge':
            merge()
        elif args.stage == 'score':
            ev.score(False)
        else:
            ev.summary()
    except BaseException:
        ev.write(ev.BASE/(tag.upper()+'_FAILED.json'),
            dict(status='FAILED', stage=tag, traceback=traceback.format_exc()))
        raise
