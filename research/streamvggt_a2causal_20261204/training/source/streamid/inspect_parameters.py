import json,struct
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from .config import Config
from .reconstruction import Reconstruction
from .objects import Objects
from .identity import Identity
from .vendor.streamvggt.models.aggregator import Aggregator
from .vendor.streamvggt.heads.camera_head import CameraHead
from .vendor.streamvggt.heads.dpt_head import DPTHead


def run(root):
    root=Path(root);linspace=torch.linspace
    def cpu_linspace(*args,**kwargs):return linspace(*args,**dict(kwargs,device='cpu'))
    # Official DINO constructor calls .item() on a linspace of dropout rates.
    # Only that temporary initialization tensor must stay on CPU under meta.
    with torch.device('meta'),patch('torch.linspace',cpu_linspace):
        backbone=nn.Module();backbone.aggregator=Aggregator();backbone.camera_head=CameraHead()
        backbone.point_head=DPTHead(2048,output_dim=4,activation='inv_log',conf_activation='expp1')
        backbone.depth_head=DPTHead(2048,output_dim=2,activation='exp',conf_activation='expp1')
        modules=dict(backbone=backbone,reconstruction=Reconstruction(Config()),objects=Objects(Config()),identity=Identity(Config()))
    p=root/'weights/model.safetensors'
    if not p.exists():p=root/'weights/model.safetensors.part'
    with p.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(length))
    (root/'weights/HEADER.json').write_text(json.dumps(header,indent=2)+'\n')
    expected=backbone.state_dict();actual={k:v for k,v in header.items() if k!='__metadata__' and not k.startswith('track_head.')}
    mismatch=[dict(name=k,expected=list(v.shape),actual=actual.get(k,{}).get('shape')) for k,v in expected.items() if k not in actual or list(v.shape)!=actual[k]['shape']]
    extra=sorted(set(actual)-set(expected))
    report=dict(parameters={k:sum(p.numel() for p in m.parameters()) for k,m in modules.items()},shape_mismatches=mismatch,unexpected_checkpoint_keys=extra,
        strict_used_backbone_shapes_match=not mismatch and not extra,backbone_weights_loaded=False,unused_official_head='track_head')
    report['trainable_parameters']=sum(report['parameters'][k] for k in ('reconstruction','objects','identity'))
    report['total_parameters']=sum(report['parameters'].values())
    (root/'PARAMETERS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':
    import sys
    run(sys.argv[1])
