from pathlib import Path
import math
from common import read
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


def reduce_scores(root, records, pairs):
    rows = {'novel4': {'psnr': [], 'ssim': [], 'lpips': [], 'absrel': [], 'rmse': []},
            'context2': {'psnr': [], 'ssim': [], 'lpips': [], 'absrel': [], 'rmse': []}}
    for record in records:
        folder = root / record['name']
        pair = pairs[record['index']]
        novel = [v for v in pair['target_ids'] if v not in pair['context_ids']]
        for file in ['render_scores.json', 'depth_scores.json']:
            scores = read(folder / file)
            assert len(scores) == 6
            frames=[int(Path(row['item']).stem.rsplit('_',1)[1]) for row in scores]
            assert len(set(frames))==6 and set(frames)==set(pair['target_ids']), (record['index'],file,frames)
            for row in scores:
                frame = int(Path(row['item']).stem.rsplit('_', 1)[1])
                for scope, frames in [('novel4', novel),
                                      ('context2', pair['context_ids'])]:
                    if frame in frames:
                        for metric in rows[scope]:
                            if metric in row:
                                assert math.isfinite(row[metric])
                                rows[scope][metric].append(row[metric])
    reduced = {}
    for scope, metrics in rows.items():
        expected = len(records) * (4 if scope == 'novel4' else 2)
        assert all(len(values) == expected for values in metrics.values())
        reduced[scope] = {k: sum(v)/len(v) for k, v in metrics.items()}
    return reduced

