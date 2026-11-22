import ast
from pathlib import Path
from sprecon.prepare_numeric_repair import adapt_trainer


def test_replay_keeps_task_losses_and_full_training_budget():
    root=Path(__file__).resolve().parents[1]
    original=(root/'experiments/superpoint_token_reconstruction_20261121_v1/source/sprecon/train.py').read_text()
    adapted=adapt_trainer(original,Path('/tmp/original_identity.json'))
    def task(text):return next(node for node in ast.parse(text).body if isinstance(node,ast.ClassDef) and node.name=='Task')
    assert ast.dump(task(original))==ast.dump(task(adapted))
    for line in original.splitlines():
        if any(token in line for token in ('index=orders[step//1043]', 'weights=schedule(step,4172)', 'for group in adam.param_groups:group[\'lr\']', 'limit=len(cfg[\'smoke_offsets\']) if a.smoke else 4172')):
            assert line in adapted
    assert 'update_in_epoch=(step+1)%1043' in adapted
    assert 'rng_by_rank=rng_by_rank' in adapted
    assert 'numeric_guard.repair_and_retry' in adapted
    assert 'assert numeric_guard.fixed' in adapted
