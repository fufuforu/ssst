from pathlib import Path
import ast
import pytest
from sprecon.prepare_siu3r import adapt_export
from sprecon.siu3r_protocol import baseline,KEYS


def test_reuse_exact_completed_historical_siu3r_epoch4():
    result=baseline()
    assert result['reused_historical_results'] and result['official_evaluator_used']
    assert result['novel']['psnr']==pytest.approx(23.670608511214617)
    assert result['training_epochs']==4 and result['windows']==1860


def test_historical_context_aggregation_matches_original_all6():
    import json
    root=Path(__file__).resolve().parents[1]
    original=json.loads((root/'experiments/qpanchor1_instok_numericfix_20261102_v4/adapted/RESULTS.json').read_text())
    result=baseline()
    for key in KEYS:assert (2*result['context'][key]+4*result['novel'][key])/6==pytest.approx(original['native'][key])


def test_export_keeps_original_prediction_and_gt_hash_contract():
    root=Path(__file__).resolve().parents[1]
    original=(root/'experiments/qpanchor1_instok_numericfix_20261102_v4/code/scripts/export_qp_anchor_instok_adapt.py').read_text()
    adapted=adapt_export(original);ast.parse(adapted)
    assert adapted.index("install_sp(model,os.environ['SP_ARM'])")<adapted.index('target=task_state(model)')
    for line in original.splitlines():
        if any(word in line for word in ('write_official_pair(', 'save_rgb(', 'save_depth(', 'assert hashes==ref', 'generate_unposed(', 'render_generated_gt(', 'parameter_updates_during_export=0')):
            assert line in adapted
    assert "assert world==4" in adapted
    assert "SSST_RUNTIME_CONFIG" not in adapted
