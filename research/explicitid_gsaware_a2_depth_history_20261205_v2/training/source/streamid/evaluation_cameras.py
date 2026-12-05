import torch

@torch.no_grad()
def align_auxiliary_cameras(scene_context,auxiliary_all,num_context):
 """Signed mean-ratio rule in a shared first-camera gauge; no GT inputs."""
 assert len(scene_context)==num_context>=2 and auxiliary_all.shape[-2:]==(4,4)
 with torch.autocast(scene_context.device.type,enabled=False):
  p=scene_context.double();a=auxiliary_all.double();pr=torch.linalg.inv(p[0])[None]@p;ar=torch.linalg.inv(a[0])[None]@a
  if not torch.isfinite(p).all() or not torch.isfinite(a).all():raise ValueError('Nonfinite auxiliary/scene camera')
  repeated_consistent=torch.allclose(pr,ar[:num_context],atol=1e-5,rtol=1e-5)
  numerator=pr[:,:3,3].mean();denominator=ar[:num_context,:3,3].mean()
  if repeated_consistent:
   scale=p.new_tensor(1.)
  else:
   if not torch.isfinite(denominator) or abs(float(denominator))<1e-8:raise ValueError('Inconsistent Context and degenerate signed mean; cannot align')
   scale=numerator/denominator
   if not torch.isfinite(scale) or scale<=0:raise ValueError('Nonpositive/nonfinite signed context scale ratio')
  aligned=ar.clone();aligned[:,:3,3]*=scale;aligned=p[0][None]@aligned
  residual=(aligned[:num_context,:3,3]-p[:,:3,3]).norm(dim=-1)
  return aligned.float(),dict(scale=float(scale),source_context_signed_mean=float(denominator),scene_context_signed_mean=float(numerator),context_center_RMSE=float(residual.square().mean().sqrt()),first_camera_gauge=True,scale_rule='verified_causal_Context_unit_scale' if repeated_consistent else 'signed_arithmetic_mean_translation_ratio',repeated_Context_consistent=bool(repeated_consistent),Context_relative_pose_max_abs=float((pr-ar[:num_context]).abs().max()),uses_GT=False)

@torch.no_grad()
def camera_only(backbone,ordered_RGB):
 """Separate cache traversal; no task heads, membership, IDs, GS or GT input."""
 backbone.reset();poses=[];intrinsics=[]
 for image in ordered_RGB:
  result=backbone(image[None,None],streaming=True)
  poses.append(result['c2w'][0,0].detach().clone());intrinsics.append(result['intrinsics'][0,0].detach().clone());del result
 return torch.stack(poses),torch.stack(intrinsics)


CAMERA_PROTOCOL='anysplat_style_existing_causal_student'

@torch.no_grad()
def predicted_render_cameras(model,frames,all_RGB,context_positions,novel_positions):
 """The tested camera-only auxiliary path. Scene always uses Context RGB only.

 Target RGB supplies cameras only, never task tokens/IDs/OME/scene updates.
 GT poses and intrinsics are deliberately absent from this API.
 This consumes and finally resets the backbone cache; finish the scene first.
 """
 c=model.c
 if model.training:raise RuntimeError('Predicted evaluation cameras require eval mode')
 ctx=list(context_positions);novel=list(novel_positions);order=ctx+novel
 if sorted(order)!=list(range(len(all_RGB))) or len(set(order))!=len(order):raise ValueError('Context/Novel partition invalid')
 pc=torch.cat([f['geometry']['c2w'] for f in frames],1)[0]
 pk=torch.cat([f['geometry']['intrinsics'] for f in frames],1)[0].clone();pk[...,:2,:]*=c.image_size/c.backbone_size
 if len(pc)!=len(ctx):raise ValueError('Context frame count mismatch')
 # Capture task state around a function that receives ONLY the backbone.
 time=model.time;used=set(model.memory.used);ids=[x.clone() for x in model.memory.ids]
 votes={key:value.clone() for key,value in model.memory.class_votes.items()}
 record_ids=[id(x) for x in model.scene_records];scene_frame_ids=[id(x) for x in model.scene_frames]
 scene=model.scene();gs=scene['gaussians'].clone();channels=scene['channels'].clone()
 try:
  poses,k=camera_only(model.backbone,all_RGB[order])
  aligned,audit=align_auxiliary_cameras(pc,poses,len(ctx));k=k.clone();k[...,:2,:]*=c.image_size/c.backbone_size
  audit['Context_K_max_abs']=float((pk-k[:len(ctx)]).abs().max())
  if not torch.allclose(pk,k[:len(ctx)],atol=1e-3,rtol=1e-5):raise ValueError('Repeated causal Context intrinsics differ')
  cameras=torch.empty_like(aligned);intrinsics=torch.empty_like(k)
  for position,j in enumerate(order):cameras[j]=aligned[position];intrinsics[j]=k[position]
  for position,j in enumerate(ctx):cameras[j]=pc[position];intrinsics[j]=pk[position]
 finally:model.backbone.reset()
 after=model.scene()
 assert model.time==time and model.memory.used==used
 assert [id(x) for x in model.scene_records]==record_ids and [id(x) for x in model.scene_frames]==scene_frame_ids
 assert len(ids)==len(model.memory.ids) and all(torch.equal(a,b) for a,b in zip(ids,model.memory.ids))
 assert votes.keys()==model.memory.class_votes.keys() and all(torch.equal(v,model.memory.class_votes[key]) for key,v in votes.items())
 assert torch.equal(gs,after['gaussians']) and torch.equal(channels,after['channels']),'Auxiliary cameras changed task scene'
 audit.update(protocol=CAMERA_PROTOCOL,uses_target_RGB_for_camera=True,uses_GT=False,scene_unchanged=True,identity_unchanged=True,auxiliary_order=order)
 return cameras,intrinsics,audit


GT_ALIGNED_PROTOCOL='gt_aligned'

@torch.no_grad()
def evaluation_render_cameras(model,frames,all_RGB,context_positions,novel_positions,
                              camera_protocol=None,gt_c2w=None,gt_k=None):
 protocol=camera_protocol or model.c.evaluation_camera_protocol
 if protocol==CAMERA_PROTOCOL:
  return predicted_render_cameras(model,frames,all_RGB,context_positions,novel_positions)
 if protocol!=GT_ALIGNED_PROTOCOL:raise ValueError('Unknown evaluation camera protocol: '+str(protocol))
 from .cameras import render_camera_gauge
 if gt_c2w is None or gt_k is None:raise ValueError('GT-aligned evaluation requires GT camera/K')
 pc=torch.cat([f['geometry']['c2w'] for f in frames],1)[0]
 pk=torch.cat([f['geometry']['intrinsics'] for f in frames],1)[0].clone();pk[...,:2,:]*=model.c.image_size/model.c.backbone_size
 ctx=list(context_positions);cameras,gauge=render_camera_gauge(pc,gt_c2w[ctx],gt_c2w)
 intrinsics=gt_k.clone()
 if intrinsics.ndim==2:intrinsics=intrinsics[None].repeat(len(cameras),1,1)
 for t,j in enumerate(ctx):cameras[j]=pc[t];intrinsics[j]=pk[t]
 return cameras,intrinsics,dict(protocol=protocol,scale=float(gauge['scale']),uses_GT=True,uses_target_RGB_for_camera=False,scene_unchanged=True,identity_unchanged=True,repeated_Context_consistent=True)
