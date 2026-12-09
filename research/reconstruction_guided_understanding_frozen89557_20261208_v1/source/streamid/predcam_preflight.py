"""Actual-GPU fail-closed gate for train/eval camera identity and GT independence."""
import random
import numpy as np
import torch
from .training import step
from .evaluation_cameras import evaluation_render_cameras


def verify(model,batch,perceptual):
 device=batch['inputs']['images'].device
 python=random.getstate();numpy=np.random.get_state();training=model.training
 devices=[device.index] if device.type=='cuda' else []
 try:
  with torch.random.fork_rng(devices=devices),torch.no_grad():
   model.reset();model.train()
   row,details=step(model,batch,None,perceptual,update=False,update_index=0)
   cameras=details['render_cameras'].clone();k=details['render_intrinsics'].clone()
   assert row['camera/GT_camera_used']==0 and row['camera/render_only_scale']==1
   del details
   poison=dict(batch,supervision=dict(batch['supervision']))
   for key in ['c2w','intrinsics']:poison['supervision'][key]=torch.full_like(batch['supervision'][key],float('nan'))
   model.reset();model.train();poison_row,details=step(model,poison,None,perceptual,update=False,update_index=0)
   assert torch.isfinite(torch.tensor(poison_row['loss/total']))
   assert torch.allclose(cameras,details['render_cameras'],atol=1e-5,rtol=1e-5)
   assert torch.allclose(k,details['render_intrinsics'],atol=1e-3,rtol=1e-5)
   del details,poison
   model.eval();model.reset();n=model.c.context_views
   frames=[model.step(image[None]) for image in batch['inputs']['images']]
   ordered=torch.cat((batch['inputs']['images'],batch['supervision']['rgb'][n:]),0)
   evalcam,evalk,audit=evaluation_render_cameras(model,frames,ordered,list(range(n)),list(range(n,len(ordered))))
   errors=dict(c2w=float((cameras-evalcam).abs().max()),intrinsics=float((k-evalk).abs().max()))
   assert torch.allclose(cameras,evalcam,atol=1e-5,rtol=1e-5),errors
   assert torch.allclose(k,evalk,atol=1e-3,rtol=1e-5),errors
   assert audit['scale']==1 and audit['repeated_Context_consistent'] and audit['scene_unchanged']
   return dict(passed=True,GT_poison_training_finite=True,train_eval_camera_errors=errors,shared_camera_path=True,
    evaluation_camera_auxiliary_detached=True,training_camera_gradients_checked=False,scene_unchanged=True,unit_scale=True,GT_cameras_used=False)
 finally:
  model.reset();model.train(training);random.setstate(python);np.random.set_state(numpy)
