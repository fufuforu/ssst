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


def test_relative_identity_is_resolved_when_sealing_and_reads_from_another_cwd(tmp_path,monkeypatch):
    from sprecon.replay_preflight import embedded_identity
    root=Path(__file__).resolve().parents[1]
    original=(root/'experiments/superpoint_token_reconstruction_20261121_v1/source/sprecon/train.py').read_text()
    source=tmp_path/'inputs';source.mkdir();identity=source/'identity.json'
    identity.write_text('{"common_trainable_parameter_sha256":"'+'a'*64+'"}')
    monkeypatch.chdir(tmp_path)
    adapted=adapt_trainer(original,Path('inputs/identity.json'))
    runtime=tmp_path/'runtime';runtime.mkdir();monkeypatch.chdir(runtime)
    actual=embedded_identity(adapted)
    assert actual.is_absolute() and actual==identity and actual.read_text()==identity.read_text()


def test_preflight_rejects_original_relative_path_bug():
    import pytest
    from sprecon.replay_preflight import embedded_identity
    broken="assert common.hexdigest()==json.loads(Path('experiments/old/identity.json').read_text())['common_trainable_parameter_sha256'],'Replay initialization differs from failed run'"
    with pytest.raises(AssertionError,match='absolute'):embedded_identity(broken)
