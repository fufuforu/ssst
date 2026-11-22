"""Real checkpoint strict loading on CPU without a GPU renderer invocation."""
from pathlib import Path
import argparse,json,sys
import torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.source.resolve()))
    from native_scannet.core import build_model,options
    from native_scannet.anchor_geometry import install
    from tokengs.options import config_defaults
    with torch.device('meta'):
        native=build_model(options().evolve(num_gs_tokens=1024,num_input_views=2))
        install(native,config_defaults['train_siu3r_unified_query_v1'],False)
    saved=torch.load(a.checkpoint,map_location='cpu',mmap=True,weights_only=False)
    state={k.removeprefix('core.reconstruction.'):v for k,v in saved['model'].items() if k.startswith('core.reconstruction.')}
    receipt=native.load_state_dict(state,strict=True,assign=True)
    assert not receipt.missing_keys and not receipt.unexpected_keys
    assert all(not p.is_meta for p in native.parameters())
    result=dict(status='PASSED',scope='real baseline checkpoint strict CPU load, no native forward/render',
        tensors=len(state),parameters=sum(p.numel() for p in native.parameters()),progress=saved['progress'],
        missing_keys=receipt.missing_keys,unexpected_keys=receipt.unexpected_keys)
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
