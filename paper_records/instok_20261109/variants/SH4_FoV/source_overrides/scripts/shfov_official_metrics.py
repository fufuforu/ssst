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

