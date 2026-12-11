import pytest
import torch
from streamid.config import Config
from streamid.identity import Identity


@pytest.mark.parametrize('checkpoint_blocks',[False,True])
@pytest.mark.parametrize('input_dtype',[torch.float32,torch.bfloat16])
def test_id_clip_autocast_scatter_and_backward(checkpoint_blocks,input_dtype,monkeypatch):
    # CPU autocast promotes index_copy inputs, while CUDA requires their
    # dtypes to match. Disable promotion only at this operation to exercise
    # the actual CUDA contract with the real CPU BF16 MOTIP decoder.
    native_index_copy=torch.Tensor.index_copy
    def strict_index_copy(destination,*args,**kwargs):
        with torch.autocast('cpu',enabled=False):
            return native_index_copy(destination,*args,**kwargs)
    monkeypatch.setattr(torch.Tensor,'index_copy',strict_index_copy)
    torch.manual_seed(39)
    c=Config(object_dim=16,id_dim=16,id_layers=2,id_head_dim=8,id_slots=8,
        id_relative_time_length=8,checkpoint_blocks=checkpoint_blocks)
    model=Identity(c).train()
    decoder_dtypes=[]
    handle=model.decoder.register_forward_hook(lambda module,args,out:decoder_dtypes.append(out[0].dtype))
    features=torch.randn(4,3,16,dtype=input_dtype,requires_grad=True)
    ids=torch.tensor([[1,2,0],[2,1,3],[3,2,1],[1,3,2]])
    valid=ids>0
    with torch.autocast('cpu',dtype=torch.bfloat16):
        result=model.training_clip(features,ids,valid,torch.Generator().manual_seed(0))
    handle.remove()
    assert decoder_dtypes==[torch.bfloat16]
    assert result['logits'].dtype==input_dtype
    assert torch.isfinite(result['logits']).all() and torch.isfinite(result['loss'])
    # Empty-prefix rows still emit NEW; invalid and first-frame queries are
    # excluded, independent of the decoder's autocast output dtype.
    assert (result['logits'][0].argmax(-1)==c.id_slots).all()
    assert not result['eligible'][0].any()
    result['loss'].backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    for module in (model.trajectory,model.decoder):
        gradients=[p.grad for p in module.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert sum(float(g.float().square().sum()) for g in gradients)>0
