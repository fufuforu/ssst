"""Read pinned VGG/LPIPS weights in place, without downloads or weight copies."""
import json
from pathlib import Path
import torch

def load_local_lpips(device):
    import lpips
    from common import sha
    pin=json.loads((Path(__file__).resolve().parent/'LOCAL_PERCEPTUAL_WEIGHTS.json').read_text())
    assert sha(pin['path'])==pin['sha256']
    assert sha(pin['LPIPS_linear_weights'])==pin['LPIPS_linear_weights_sha256']
    # Disable torchvision's downloader during construction, then explicitly
    # replace EVERY trunk parameter from the exact original ImageNet weights.
    model=lpips.LPIPS(net='vgg',pnet_rand=True,model_path=pin['LPIPS_linear_weights'],verbose=False)
    state=torch.load(pin['path'],map_location='cpu',weights_only=True)
    mapped={}
    for name in model.net.state_dict():
        _,layer,parameter=name.split('.')
        mapped[name]=state['features.'+layer+'.'+parameter]
    model.net.load_state_dict(mapped,strict=True)
    assert all(torch.equal(value,mapped[name]) for name,value in model.net.state_dict().items())
    model.pnet_rand=False  # the constructed trunk has now been fully restored
    del state,mapped
    return model.to(device).eval().requires_grad_(False)
