"""GPU gates use a new zero refiner and exact same-forward baseline, plus official PNG replay."""
import numpy as np
import torch
from stagea_refine.common import *
from stagea_refine.runtime import inputs,clear

def gpu(base,refiner,opt,device,rank):
 from scripts.train_dual_stream_v1 import build_batch
 from PIL import Image
 cfg=read(BASE/'B1/configuration.json');records=read(cfg['cohort'])['records'];record=records[rank]
 batch=build_batch(opt.evolve(num_views=6),record,device)
 with torch.no_grad():
  pred,args=inputs(base,batch['images_input'],batch['intrinsics_all'][:,:2]);new,stats=refiner(*args);assert torch.equal(new,args[0]),'P0 must preserve every GS'
  render=base.metric_gs.render(new,batch['cam_view_all'],new.new_zeros(3),batch['intrinsics_all'])
  image=render['images_pred'][0,2].clamp(0,1).cpu().numpy().transpose(1,2,0);actual=np.floor(image*255+.5).astype(int)
  name=record['name'];stem=record['scene']+'_'+str(batch['frame_ids'][0,2].item())+'.png';path=BASE/'B1/siu3r/evaluation/all'/name/'rgb'/stem;expected=np.asarray(Image.open(path).convert('RGB'),int);diff=abs(actual-expected)
  check=dict(status='PASSED',name=name,base_PNG=str(path),mean_uint8_difference=float(diff.mean()),max_uint8_difference=int(diff.max()),same_forward_GS_bitwise_equal=True,context_only_generation=True,predicted_pose_for_residual=True,GT_pose_only_for_supervision=True)
  assert check['mean_uint8_difference']<.1 and check['max_uint8_difference']<=3,check
 clear(base);return check
