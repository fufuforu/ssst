"""Reproduce the failed rank0/epoch0/sample32 camera geometry on CPU."""
import json,os,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.utils.data.distributed import DistributedSampler
base=Path('/space/mawb/streamvggt_motip_v1_20261129')
sys.path.insert(0,str(base/'formal_a2coverage_zero1_v2/source'))
from streamid.backbone import FrozenStreamVGGT
from streamid.data import SequenceDataset
from streamid.vendor.streamvggt.utils.pose_enc import pose_encoding_to_extri_intri
from streamid.cameras import render_camera_gauge
out=base/'scale_failure_diagnosis_v1';out.mkdir(exist_ok=True)
torch.set_num_threads(8);tick=time.monotonic()
protocol=json.loads((base/'formal_a2coverage_zero1_v2/DATA_PROTOCOL.json').read_text())
dataset=SequenceDataset(protocol['manifest'],'train','/space/mawb/object_guided_streaming_b2_20261126/data_cache')
sampler=DistributedSampler(dataset,num_replicas=8,rank=0,seed=42,shuffle=True,drop_last=False)
sampler.set_epoch(0);index=list(sampler)[31];sample=dataset[index]
print(json.dumps(dict(index=index,record=sample['metadata'],stage='loading frozen backbone')),flush=True)
(out/'FAILED_SAMPLE.json').write_text(json.dumps(dict(index=index,record=sample['metadata'],rank=0,epoch=0,update=32),indent=2)+'\n')
verified=json.loads((base/'weights/VERIFIED.json').read_text())
backbone=FrozenStreamVGGT(verified['path'],verified['sha256']).eval()
images=sample['inputs']['images'][None]
rgb=F.interpolate(images.flatten(0,1),(518,518),mode='bilinear',align_corners=False,antialias=True).reshape(1,4,3,518,518)
print(json.dumps(dict(stage='CPU camera forward',seconds=time.monotonic()-tick)),flush=True)
with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
    layers,start=backbone.aggregator(rgb)
    poses=backbone.camera_head(layers)
    extrinsics,k=pose_encoding_to_extri_intri(poses[-1],(518,518))
    homogeneous=torch.eye(4).expand(1,4,4,4).clone();homogeneous[:,:,:3,:]=extrinsics
    pred=torch.linalg.inv(homogeneous)[0]
gt=sample['supervision']['c2w'][:4];render=sample['supervision']['c2w'][4:]
result=dict(pred_context=pred,gt_context=gt,gt_render=render,record=sample['metadata'],sample_index=index,
    frozen_weights_sha256=verified['sha256'],backend='CPU FP32 MATH; same model path, GPU numeric reproduction not claimed')
torch.save(result,out/'CAMERA_INPUTS.pt')
def inspect(amp):
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):
        rotation=pred[0,:3,:3]@gt[0,:3,:3].T
        source=(gt[:,:3,3]-gt[0,:3,3])@rotation.T;target=pred[:,:3,3]-pred[0,:3,3]
        numerator=(source*target).sum();denominator=source.square().sum();scale=numerator/denominator
        try:
            _,gauge=render_camera_gauge(pred,gt,render);error=None
        except Exception as e:error=str(e)
    return dict(scale=float(scale),numerator=float(numerator),denominator=float(denominator),
        old_function_error=error,source=source.tolist(),target=target.tolist())
diagnostic=dict(sample_index=index,record=sample['metadata'],fp32=inspect(False),bf16_outer_autocast=inspect(True),
    pred_context=pred.tolist(),gt_context=gt.tolist(),seconds=time.monotonic()-tick)
(out/'DIAGNOSIS.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
print(json.dumps(diagnostic,indent=2),flush=True)
