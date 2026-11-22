import pytest
from sprecon.tensorboard_compare import summarize


def records():
    return [dict(arm='B1',window='room_context0_1',frame=i,split='context' if i<2 else 'novel',
                 psnr=30 if i<2 else 20,ssim=.9,lpips=.1,depth_mae_m=.2,depth_rmse_m=.3) for i in range(6)]


def test_training_context_is_not_mixed_into_heldout_novel_summary():
    metrics=summarize(records(),'B1',expected_windows=1)
    assert metrics['eval_epoch4/novel_psnr']==20
    assert metrics['eval_epoch4/context_psnr']==30
    assert set(metrics)=={f'eval_epoch4/{split}_{name}' for split in ('novel','context') for name in ('psnr','ssim','lpips','depth_mae_m','depth_rmse_m')}


@pytest.mark.parametrize('invalid',[lambda r:r+r[:1],lambda r:r[:-1],lambda r:[dict(x,arm='B0') for x in r]])
def test_reject_duplicate_incomplete_or_wrong_arm_results(invalid):
    with pytest.raises(AssertionError):summarize(invalid(records()),'B1',expected_windows=1)
