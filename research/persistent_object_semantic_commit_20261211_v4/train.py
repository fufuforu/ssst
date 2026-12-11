"""Same four-epoch A2 objectives, frozen geometry/B0c, causal predicted training history."""
import os,sys,json,random,time,gc,datetime,traceback
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.utils.data.distributed import DistributedSampler
from common import ROOT,VARIANTS,load,seed,sha,write,frozen_hash
from startup_state import startup_state
from streamid.data import SequenceDataset,move_batch
from streamid.losses import understanding_loss,teacher_forced_scene
from streamid.training import global_mask_loss
from streamid.recipe import schedule
from streamid.evaluation_cameras import auxiliary_camera_prediction,render_cameras_from_auxiliary
from streamid.checkpoint_shards import cpu,atomic_save
from streamid.formal_train import average_gradients

def objective(model,batch,return_loss_terms=False):
    c=model.c;truth=batch['supervision'];n=2
    with torch.no_grad():poses,intr=auxiliary_camera_prediction(model.backbone,truth['rgb'],camera_gradients=False)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        result=model(batch['inputs']['images'][None]);geometry=result['geometry'];k=geometry['intrinsics'].clone();k[...,:2,:]*=c.image_size/c.backbone_size
        local_truth=dict(c2w=geometry['c2w'][0].detach(),k=k[0].detach(),semantic=truth['semantic'][:2],instance=truth['instance'][:2])
        terms,diagnostic=understanding_loss(model,result,local_truth,model.renderer)
        _,channels=teacher_forced_scene(result,diagnostic,c.id_slots)
        # Same OME and teacher-forced loss rendering as89557. No GT feeds the guided forward.
        scenes,stats=model.training_scenes(result,channels)
        with torch.no_grad():
            cameras,render_k,gauge=render_cameras_from_auxiliary(geometry['c2w'][0],k[0],poses,intr,[0,1],[2,3],c.image_size,c.backbone_size)
        assert not gauge['uses_GT']
        nb_render=model.renderer(scenes[-1]['gaussians'],scenes[-1]['channels'],cameras[None,2:],render_k[None,2:],detach_geometry_for_masks=True)
        nb,nd=global_mask_loss(nb_render['masks'][0],truth['semantic'][2:],truth['instance'][2:],diagnostic['id']['mapping'],c.id_slots)
        global_terms=[]
        for j in [0,1]:
            rendered=model.renderer(scenes[-1]['gaussians'],scenes[-1]['channels'],geometry['c2w'][:,j:j+1],k[:,j:j+1],detach_geometry_for_masks=True)
            global_terms.append(global_mask_loss(rendered['masks'][0],truth['semantic'][j:j+1],truth['instance'][j:j+1],diagnostic['id']['mapping'],c.id_slots))
        gb=torch.stack([x[0] for x in global_terms]).mean();gd=torch.stack([x[1] for x in global_terms]).mean()
        total=terms['total']+c.lambda_mask*(c.novel_mask_weight*(c.mask_bce_weight*nb+c.mask_dice_weight*nd)+c.global_mask_weight*(c.mask_bce_weight*gb+c.mask_dice_weight*gd))
        total=total+sum(p.sum()*0 for p in model.objects.parameters() if p.requires_grad)
        # All RGB/SSIM/LPIPS/depth/distillation/opacity/geometry losses are constants
        # for this trainable scope: routing is discrete and GS/camera heads are frozen.
        # They are not new losses and cannot update the understanding parameters.
    if not torch.isfinite(total):raise FloatingPointError('Nonfinite original understanding objective')
    if return_loss_terms:return total,terms,diagnostic,result
    return total,dict(**{key:float(v.detach()) for key,v in terms.items()},novel_mask_bce=float(nb),novel_mask_dice=float(nd),global_mask_bce=float(gb),global_mask_dice=float(gd),queries=[int(x.sum()) for x in result['query_valid'][0]],history_stats=dict(getattr(getattr(model.objects,'history_guidance',None),'stats',{}))),result

if __name__=='__main__':
    raise SystemExit('Use persistent_gpu_gate.py or persistent_train.py; no eight-GPU training in v2')
