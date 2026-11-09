"""Strict public-weight SIU3R evaluation using the unmodified multiview model."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

BASE = Path(os.environ['INSTOK_EVAL_ARM_ROOT'])
from support import resolve_eval_config
EVAL_CONFIG = resolve_eval_config(BASE)
sys.path.insert(0, EVAL_CONFIG['official_source'])
WEIGHT = Path(EVAL_CONFIG['checkpoint'])
EXPECTED_WEIGHT = EVAL_CONFIG['checkpoint_sha256']
ARTIFACT = Path(EVAL_CONFIG['artifact_root'])


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify():
    from support import verify_run
    verify_run(BASE)
















def segmentation(root, names):
    """Same official metrics; immediately encode each window's AP masks as RLE."""
    import torch
    import numpy as np
    from src.evaluator import Evaluator
    from src.config import EvaluatorCfg
    from src.utils.scannet_constant import PANOPTIC_SEMANTIC2NAME, STUFF_CLASSES, THING_CLASSES
    cfg = EvaluatorCfg(dataset_name='scannet', id2label=PANOPTIC_SEMANTIC2NAME,
                       stuffs=STUFF_CLASSES, things=THING_CLASSES, device='cpu',
                       eval_image_quality=False, eval_depth_quality=False)
    e = Evaluator(cfg)
    e.setup()
    for index, name in enumerate(sorted(names)):
        folder = root / name
        for view in ('context', 'target'):
            data = e.process_segmentation(folder/(view+'_seg_pred'), folder/(view+'_seg_gt'))
            getattr(e, view+'_miou').update(data['pred_semantics'], data['gt_semantics'])
            getattr(e, view+'_pq').update(
                torch.stack([data['pred_semantics'], data['pred_instances']], dim=-1),
                torch.stack([data['gt_semantics'], data['gt_instances']], dim=-1))
            getattr(e, view+'_mAP').update([data['map_pred']], [data['map_gt']])
            del data
        if index % 20 == 0:
            print('SEGMENTATION', index+1, '/', len(names), flush=True)

    def itemize(value):
        if isinstance(value, torch.Tensor): return value.tolist()
        if isinstance(value, dict): return {k: itemize(v) for k, v in value.items()}
        return value

    result = {}
    for view in ('context', 'target'):
        for metric, label in [('miou', 'ious'), ('pq', 'pqs')]:
            values = itemize(getattr(e, view+'_'+metric).compute())
            result[view+'_'+label+'_per_class'] = values
            result[view+'_'+metric] = float(np.mean(values))
        result[view+'_map'] = itemize(getattr(e, view+'_mAP').compute())
    return result


def score(smoke):
    import torch
    from src.evaluator import Evaluator
    from src.config import EvaluatorCfg
    from src.utils.scannet_constant import PANOPTIC_SEMANTIC2NAME, STUFF_CLASSES, THING_CLASSES
    torch.set_num_threads(4)
    verify()
    receipt = read(BASE / ('SMOKE_EXPORT_COMPLETE.json' if smoke else 'EXPORT_COMPLETE.json'))
    assert receipt['status'] == 'PASSED'
    root = Path(receipt['output'])
    cfg = EvaluatorCfg(dataset_name='scannet', id2label=PANOPTIC_SEMANTIC2NAME,
                       stuffs=STUFF_CLASSES, things=THING_CLASSES, device='cuda',
                       eval_context_miou=False, eval_context_pq=False, eval_context_map=False,
                       eval_target_miou=False, eval_target_pq=False, eval_target_map=False)
    evaluator = Evaluator(cfg)
    evaluator.setup()
    target8 = evaluator.evaluate(str(root))
    del evaluator
    torch.cuda.empty_cache()
    seg = segmentation(root, [r['name'] for r in receipt['records']])
    if smoke:
        # With only three windows, the unchanged official accumulation fits CPU
        # memory. Verify all per-class and AP values against the streamed path.
        native_cfg = EvaluatorCfg(dataset_name='scannet', id2label=PANOPTIC_SEMANTIC2NAME,
            stuffs=STUFF_CLASSES, things=THING_CLASSES, device='cpu',
            eval_image_quality=False, eval_depth_quality=False)
        native = Evaluator(native_cfg)
        native.setup()
        expected = native.evaluate(str(root))
        def check(a, b):
            if isinstance(a, dict):
                assert set(a) == set(b)
                for k in a: check(a[k], b[k])
            elif isinstance(a, list):
                assert len(a) == len(b)
                for x, y in zip(a, b): check(x, y)
            else: assert abs(a-b) < 1e-7, (a, b)
        check(seg, expected)
        write(BASE/'SMOKE_SCORER_CONTRACT.json', dict(status='PASSED', windows=3,
              comparison='streamed RLE metric updates vs unmodified official evaluate', tolerance=1e-7))
    target8.update(seg)
    # Filter the official evaluator's per-image scores, retaining precisely the
    # original four novel targets. Both scores use the identical rendered PNGs.
    rows = {'novel4': {'psnr': [], 'ssim': [], 'lpips': [], 'absrel': [], 'rmse': []},
            'original_target6': {'psnr': [], 'ssim': [], 'lpips': [], 'absrel': [], 'rmse': []}}
    provenance = read(Path(__file__).resolve().parent / 'PROTOCOL_AUDIT.json')['records']
    for record in receipt['records']:
        folder = root / record['name']
        original = provenance[record['index']]
        for file in ['render_scores.json', 'depth_scores.json']:
            scores = read(folder / file)
            assert len(scores) == 8
            for row in scores:
                frame = int(Path(row['item']).stem.rsplit('_', 1)[1])
                for scope, frames in [('novel4', original['novel_ids']),
                                      ('original_target6', original['original_target6_ids'])]:
                    if frame in frames:
                        for metric in rows[scope]:
                            if metric in row:
                                assert math.isfinite(row[metric])
                                rows[scope][metric].append(row[metric])
    reduced = {}
    for scope, metrics in rows.items():
        expected = receipt['windows'] * (4 if scope == 'novel4' else 6)
        assert all(len(values) == expected for values in metrics.values())
        reduced[scope] = {k: sum(v)/len(v) for k, v in metrics.items()}
    result = dict(status='PASSED', windows=receipt['windows'], scenes=receipt['scenes'],
                  target8=target8, **reduced, context_views=4,
                  checkpoint_sha256=EXPECTED_WEIGHT, protocol_sha256=receipt['protocol_sha256'],
                  camera_protocol='official unposed RGB+known K generation; GT poses for rendering only',
                  renderer='original InstTok SH1 full pixel K gsplat; unchanged from its 2view evaluation',
                  caveat='InstTok D trained4/evaluated4; same input/target frames as SIU3R custom4view, original InstTok renderer preserved', training_context_views=4, token_count=4096, cumulative_epochs=EVAL_CONFIG['cumulative_epochs'], source_run=EVAL_CONFIG['source_run'])
    write(BASE / ('SMOKE_RESULTS.json' if smoke else 'RESULTS.json'), result)
    if not smoke:
        assert receipt['windows'] == 1860 and receipt['scenes'] == 312
        write(BASE / 'FORMAL_COMPLETE.json', dict(status='PASSED', windows=1860, scenes=312,
              checkpoint_sha256=EXPECTED_WEIGHT, results_sha256=sha(BASE/'RESULTS.json')))
    return result


def summary():
    verify()
    formal = read(BASE / 'FORMAL_COMPLETE.json')
    result = read(BASE / 'RESULTS.json')
    assert formal['status'] == result['status'] == 'PASSED'
    assert formal['results_sha256'] == sha(BASE/'RESULTS.json')
    write(BASE / 'SUMMARY_COMPLETE.json', dict(status='PASSED', windows=1860, scenes=312,
          checkpoint_sha256=EXPECTED_WEIGHT, novel4=result['novel4'],
          original_target6=result['original_target6'], target8=result['target8']))

