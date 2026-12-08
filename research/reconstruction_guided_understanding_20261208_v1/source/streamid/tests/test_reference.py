from pathlib import Path
import types
import torch
from streamid.vendor.motip.id_decoder import IDDecoder


def test_motip_original_logits_parity():
    path=Path(__file__).with_name('official_motip_id_decoder.py.txt')
    original=path.read_text().replace('from models.misc import','from streamid.vendor.motip.misc import').replace(
        'from models.ffn import','from streamid.vendor.motip.ffn import')
    module=types.ModuleType('official_motip_reference');exec(compile(original,str(path),'exec'),module.__dict__)
    torch.manual_seed(12)
    args=dict(feature_dim=16,id_dim=16,ffn_dim_ratio=4,num_layers=3,head_dim=8,
        num_id_vocabulary=8,rel_pe_length=8,use_aux_loss=False,use_shared_aux_head=True)
    reference=module.IDDecoder(**args).eval();adapted=IDDecoder(**args).eval()
    adapted.load_state_dict(reference.state_dict(),strict=True)
    info=dict(trajectory_features=torch.randn(1,1,4,3,16),trajectory_id_labels=torch.randint(0,8,(1,1,4,3)),
        trajectory_times=torch.arange(4)[None,None,:,None].expand(1,1,4,3),trajectory_masks=torch.zeros(1,1,4,3,dtype=torch.bool),
        unknown_features=torch.randn(1,1,3,3,16),unknown_times=torch.arange(1,4)[None,None,:,None].expand(1,1,3,3),
        unknown_masks=torch.zeros(1,1,3,3,dtype=torch.bool))
    expected=reference(info,False)[0];actual=adapted(info,False)[0]
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
