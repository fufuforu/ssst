"""Strict public-weight SIU3R evaluation using the unmodified official paired model."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'source'))
WEIGHT = Path('/space/mawb/SIU3R/pretrained_weights/siu3r_epoch100.ckpt')
EXPECTED_WEIGHT = '0c6b3e6eac8a44a864ec98c07b417aabcce4a12e510bed5f46c77afed74e46a0'
ARTIFACT = Path('/space/blocks/mawb_siu3r_public_epoch100_official2view_parallel_20261108_v1')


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
    pins = read(BASE / 'PINS.json')
    for filename, expected in pins['files'].items():
        assert sha(BASE / filename) == expected, filename
    assert sha(WEIGHT) == EXPECTED_WEIGHT
    return pins


def config(output):
    from hydra import compose, initialize_config_dir
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import open_dict
    from src.config import load_typed_root_config
    with initialize_config_dir(config_dir=str(BASE / 'source/configs'), version_base=None):
        cfg = compose(config_name='main', return_hydra_config=True,
                      overrides=['mode=test', 'experiment=public_epoch100_official2view',
                                 'trainer.devices=1',
                                 'datamodule.dataset_cfg.num_extra_context_views=0',
                                 'pipeline.visualizer.log_gaussian_ply=false',
                                 'pipeline.visualizer.log_colored_depth=false',
                                 'pipeline.visualizer.log_rendered_video=false'])
        with open_dict(cfg):
            cfg.hydra.runtime.output_dir = str(output)
            cfg.datamodule.dataset_cfg.data_dir = '/space/mawb/SIU3R/data/scannet'
            cfg.datamodule.dataset_cfg.val_pair_json = str(BASE / 'val_pair.json')
            cfg.pipeline.pretrained_weights_path = '/space/mawb/SIU3R/pretrained_weights'
        HydraConfig.instance().set_config(cfg)
        with open_dict(cfg):
            del cfg['hydra']
        return load_typed_root_config(cfg)


def load_weights(model):
    import torch
    checkpoint = torch.load(WEIGHT, map_location='cpu', weights_only=False, mmap=True)
    state = {k[len('model.'):]: v for k, v in checkpoint['state_dict'].items()
             if k.startswith('model.')}
    assert state
    assert set(model.state_dict()) == set(state), (set(model.state_dict())-set(state),set(state)-set(model.state_dict()))
    # No strict=False, renamed keys, resized tensors, or initialized task parameters.
    model.load_state_dict(state, strict=True, assign=True)
    return len(state)


def dataset():
    from src.data.components.scannet_dataset import ScanNetDataset
    return ScanNetDataset(root='/space/mawb/SIU3R/data/scannet', train=False,
                          seg_task='panoptic', num_extra_context_views=0,
                          num_extra_target_views=4,
                          val_pair_json=str(BASE / 'val_pair.json'))


def batch_for(ds, index):
    from src.data.datamodules.scannet_datamodule import collate_fn
    item = ds[index]
    assert item is not None, index
    batch = collate_fn([item])
    pair = read(BASE / 'val_pair.json')[index]
    assert batch['scene_names'] == [pair['scan']]
    assert batch['context_views_id'] == [pair['context_ids']]
    assert batch['target_views_id'] == [pair['target_ids']]
    assert tuple(batch['context_views_images'].shape) == (1, 2, 3, 256, 256)
    assert tuple(batch['target_views_images'].shape) == (1, 6, 3, 256, 256)
    return batch


def to_device(value, device):
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [to_device(v, device) for v in value]
    return value


def preflight():
    import torch
    from src.models.model import SIU3RModel
    torch.set_num_threads(4)
    verify()
    cfg = config(ARTIFACT / 'preflight')
    model = SIU3RModel(cfg.pipeline.model)
    count = load_weights(model)
    ds = dataset()
    assert len(ds) == 1860
    for index in (0, 930, 1859):
        batch = batch_for(ds, index)
        assert torch.isfinite(batch['context_views_images']).all()
        assert torch.isfinite(batch['target_views_extrinsics']).all()
    write(BASE / 'CPU_PREFLIGHT.json', dict(status='PASSED', strict_task_state_keys=count,
          checkpoint_sha256=EXPECTED_WEIGHT, cpu_dataset_indices=[0, 930, 1859],
          gpu_forward_verified=False, model='SIU3RModel',
          checkpoint_identity='official public epoch100 paired2view checkpoint'))


def export(smoke, shard=None):
    import torch
    from src.pipeline import Pipeline
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(0)
    verify()
    assert read(BASE / 'CPU_PREFLIGHT.json')['status'] == 'PASSED'
    if not smoke:
        assert read(BASE / 'SMOKE_PASSED.json')['status'] == 'PASSED'
    assert smoke or shard in range(4)
    plan = read(BASE / 'SHARD_PLAN.json')
    scope = 'smoke' if smoke else 'shard_%02d' % shard
    output = ARTIFACT / scope / 'target6'
    output.mkdir(parents=True, exist_ok=False)
    cfg = config(output)
    pipe = Pipeline(cfg)
    count = load_weights(pipe.model)
    pipe.eval().requires_grad_(False).cuda()
    versions = {k: p._version for k, p in pipe.model.named_parameters()}
    ds = dataset()
    pairs = read(BASE / 'val_pair.json')
    records = []
    indices = [0,930,1859] if smoke else plan['shards'][shard]['indices']
    from PIL import Image
    for index in indices:
        start = time.monotonic()
        batch = to_device(batch_for(ds, index), 'cuda')
        inference_batch = dict(batch)
        # Labels are retained only in the separate batch passed to the PNG writer.
        inference_batch['context_mask_labels'] = None
        inference_batch['context_class_labels'] = None
        with torch.inference_mode():
            result = pipe.step_w_query_class_logit_lift(inference_batch, index)
        gaussians, rendered, _, _, _, _, _, target_sem, target_ins, seg_infos = result
        assert torch.isfinite(rendered['render_color']).all()
        assert torch.isfinite(rendered['render_depth']).all()
        pair = pairs[index]
        # Official helper extracts contexts in sorted target order. Map them back
        # to the JSON's original-pair-first order before exporting context PNGs.
        positions = [pair['target_ids'].index(v) for v in pair['context_ids']]
        context_sem, context_ins = target_sem[:, positions], target_ins[:, positions]
        pipe.visualizer.add(save_dir=str(output), batch=batch, render_output=rendered,
            gaussians=gaussians, context_semantic_ids=context_sem,
            context_instance_ids=context_ins, target_semantic_ids=target_sem,
            target_instance_ids=target_ins, context_seg_infos=seg_infos,
            target_seg_infos=seg_infos)
        pipe.visualizer.write_files()
        pipe.visualizer.pool.clear()
        name = pair['scan'] + '_context' + '_'.join(map(str, pair['context_ids']))
        folder = output / name
        for sub, frames in [('rgb', pair['target_ids']), ('rgb_gt', pair['target_ids']),
                            ('depth', pair['target_ids']), ('depth_gt', pair['target_ids']),
                            ('target_seg_pred', pair['target_ids']), ('target_seg_gt', pair['target_ids']),
                            ('context_seg_pred', pair['context_ids']), ('context_seg_gt', pair['context_ids'])]:
            infix = '_pred' if sub.endswith('seg_pred') else '_gt' if sub.endswith('seg_gt') else '_'
            expected = {pair['scan'] + infix + str(v) + '.png' for v in frames}
            actual = {f.name for f in (folder / sub).glob('*.png')}
            assert actual == expected, (index, sub, actual, expected)
            for filename in expected:
                with Image.open(folder / sub / filename) as image:
                    assert image.size == (256, 256)
                    image.verify()
        for frame in pair['context_ids']:
            filename = pair['scan'] + '_pred' + str(frame) + '.png'
            assert sha(folder/'context_seg_pred'/filename) == sha(folder/'target_seg_pred'/filename)
        assert versions == {k: p._version for k, p in pipe.model.named_parameters()}
        record = dict(index=index, name=name, context_ids=pair['context_ids'],
                      target_ids=pair['target_ids'],
                      novel_ids=[v for v in pair['target_ids'] if v not in pair['context_ids']],
                      seconds=time.monotonic()-start,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      generation_rgb_sha256=hashlib.sha256(batch['context_views_images'].cpu().contiguous().numpy().tobytes()).hexdigest())
        records.append(record)
        with (BASE / (scope + '_progress.jsonl')).open('a') as f:
            f.write(json.dumps(record) + '\n')
            f.flush()
        print(json.dumps(record), flush=True)
        del result, gaussians, rendered, target_sem, target_ins, context_sem, context_ins, batch, inference_batch
    receipt = dict(status='PASSED', windows=len(records),
                   scenes=len({pairs[i]['scan'] for i in indices}),
                   checkpoint_sha256=EXPECTED_WEIGHT, protocol_sha256=sha(BASE/'val_pair.json'),
                   strict_task_state_keys=count, parameter_updates=0,
                   parameter_versions_unchanged=True, optimizer_created=False,
                   context_views=2, novel_views=4, target_views=6,
                   renderer='unmodified official SplattingCUDA', output=str(output), records=records)
    receipt['shard'] = shard
    receipt['plan_sha256'] = sha(BASE/'SHARD_PLAN.json')
    write(BASE / ('SMOKE_EXPORT_COMPLETE.json' if smoke else 'SHARD_%02d_COMPLETE.json' % shard), receipt)
    if smoke:
        # Release the model before LPIPS/segmentation scoring on the same GPU.
        del pipe, ds
        torch.cuda.empty_cache()
        scores = score(True)
        write(BASE / 'SMOKE_PASSED.json', dict(status='PASSED', windows=3,
              checkpoint_sha256=EXPECTED_WEIGHT, official_scoring_passed=True,
              novel4_psnr=scores['novel4']['psnr']))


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
    target6 = evaluator.evaluate(str(root))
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
    target6.update(seg)
    # Filter the official evaluator's per-image scores, retaining precisely the
    # original four novel targets. Both scores use the identical rendered PNGs.
    reduced=reduce_scores(root,receipt['records'],read(BASE/'val_pair.json'))
    result = dict(status='PASSED', windows=receipt['windows'], scenes=receipt['scenes'],
                  target6=target6, **reduced, context_views=2,
                  checkpoint_sha256=EXPECTED_WEIGHT, protocol_sha256=receipt['protocol_sha256'],
                  camera_protocol='official unposed RGB+known K generation; GT poses for rendering only',
                  renderer='official SH4 FoV RGB/depth; official gsplat query logits',
                  caveat='Official paired model/renderer on original2view1860 protocol. Same windows and scoring scopes as InstTok; distinct native model/render implementations. No guarantee of reproducing paper25.96.')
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
    from comparison import write_comparison
    write_comparison(BASE, result)
    write(BASE / 'SUMMARY_COMPLETE.json', dict(status='PASSED', windows=1860, scenes=312,
          checkpoint_sha256=EXPECTED_WEIGHT, novel4=result['novel4'],
          context2=result['context2'], target6=result['target6']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['preflight', 'smoke', 'export', 'score', 'summary'])
    args = parser.parse_args()
    try:
        if args.stage == 'preflight': preflight()
        elif args.stage == 'smoke': export(True)
        elif args.stage == 'export': raise RuntimeError('Use parallel.py shard')
        elif args.stage == 'score': score(False)
        else: summary()
    except BaseException:
        write(BASE / (args.stage.upper() + '_FAILED.json'),
              dict(status='FAILED', stage=args.stage, traceback=traceback.format_exc()))
        raise
