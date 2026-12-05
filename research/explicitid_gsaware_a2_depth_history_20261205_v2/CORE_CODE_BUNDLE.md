# v2核心代码合集

[状态/依据/差异](README.md)。以下是本次快照原文，不能当作GPU已验证的证明。

## config.py

[原文件](training/source/streamid/config.py)

```python
from dataclasses import asdict, dataclass


@dataclass
class Config:
    id_association_mode: str = 'explicit_history_prototype'
    id_new_threshold: float = 0.18864953517913818  # fixed before this training; identical at final evaluation
    id_association_weight: float = 1.
    id_gate_weight: float = .5
    ome_mode: str = 'update'
    ome_dim: int = 256
    ome_gaussian_aware: bool = True
    ome_group_dim: int = 256
    ome_rope_pairs_per_axis: int = 42
    ome_rope_rho_ref: float = 4.5
    ome_median_iterations: int = 8
    ome_radius_floor: float = 1e-4
    understanding_memory: str = 'a2_sigmoid_many_to_one_causal'
    object_query_init: str = 'a2_sam_xyzrgb_superpoint_plus_two_stuff'
    object_superpoint_dim: int = 256
    geometry_source: str = 'depth_unprojected'
    isolate_understanding: bool = True
    tokens_per_frame: int = 1024
    anchor_sampling: str = 'fps'
    children: int = 16
    object_queries: int = 0  # compatibility field; no learned fallback slots
    feature_dim: int = 2048
    reconstruction_dim: int = 2048
    reconstruction_layers: int = 12
    reconstruction_heads: int = 16
    color_layers: int = 6
    rgb_patch_size: int = 16
    scale_cap: float = .075
    sh_rest_scale: float = .1
    context_views: int = 2
    novel_views: int = 2
    id_feature_dim: int = 256
    object_dim: int = 2048
    object_layers: int = 4
    object_heads: int = 16
    object_self_attention: bool = True
    id_slots: int = 256
    id_dim: int = 256
    id_layers: int = 6
    id_head_dim: int = 32
    id_relative_time_length: int = 4096
    backbone_size: int = 518
    image_size: int = 256
    checkpoint_blocks: bool = True
    no_object_weight: float = .1
    class_cost: float = 2.
    bce_cost: float = 5.
    dice_cost: float = 5.
    render_depth_weight: float = .1
    render_depth_keep_fraction: float = .3
    render_depth_detach: bool = False
    render_depth_normalize_by_mean: bool = False
    render_depth_use_alpha_mask: bool = False
    render_depth_loss_type: str = 'MSE'
    evaluation_camera_protocol: str = 'anysplat_style_existing_causal_student'
    lambda_cls: float = .2
    lambda_mask: float = .5
    mask_bce_weight: float = 1.
    mask_dice_weight: float = 1.
    lambda_id: float = .1
    novel_mask_weight: float = 1.
    lpips_weight: float = .05
    ssim_weight: float = .2
    opacity_weight: float = .01
    confidence_threshold: float = .05
    id_threshold: float = .1
    mask_threshold: float = .5
    min_mask_pixels: int = 1
    support_purity: float = .5
    mask_nms_iou: float = .7
    alpha_threshold: float = .05
    global_mask_weight: float = 1.
    learning_rate: float = 1e-4
    weight_decay: float = .05
    epochs: int = 4
    def to_dict(self):
        return asdict(self)

```

## objects.py

[原文件](training/source/streamid/objects.py)

```python
"""2048-D queries read frozen StreamVGGT patch features through trained adapters."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .a2_superpoints import UnifiedQueryConfig,SuperpointQueryInitializer,scatter_mean

class ObjectLayer(nn.Module):
    def __init__(self,c):
        super().__init__();d=c.object_dim
        self.cross=nn.MultiheadAttention(d,c.object_heads,batch_first=True)
        self.self_attention=nn.MultiheadAttention(d,c.object_heads,batch_first=True)
        self.norms=nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.ffn=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))

    def forward(self,q,memory,pos):
        q=self.norms[0](q+self.cross(q+pos,memory,memory,need_weights=False)[0])
        positioned=q+pos
        q=self.norms[1](q+self.self_attention(positioned,positioned,q,need_weights=False)[0])
        return self.norms[2](q+self.ffn(q))

class Objects(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;d=c.object_dim
        self.geometry_input=nn.Sequential(nn.LayerNorm(c.reconstruction_dim),nn.Linear(c.reconstruction_dim,d))
        self.color_input=nn.Sequential(nn.LayerNorm(c.reconstruction_dim),nn.Linear(c.reconstruction_dim,d))
        self.fusion_norm=nn.LayerNorm(d)
        if c.object_queries != 0:raise ValueError("Dynamic A2 queries require object_queries=0")
        self.layers=nn.ModuleList([ObjectLayer(c) for _ in range(c.object_layers)])
        self.classifier=nn.Linear(d,21)
        self.anchor_projection=nn.Linear(d,d);self.object_projection=nn.Linear(d,d)
        self.logit_scale=nn.Parameter(torch.tensor(math.log(1/.07)))
        # Independent trainable understanding pooling; no reconstruction weights shared.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261203)
            spdim=c.object_superpoint_dim
            self.sp_input=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,spdim))
            self.sp_pool=SuperpointQueryInitializer(UnifiedQueryConfig(dim=spdim,max_superpoints=512))
            self.sp_to_query=nn.Sequential(nn.LayerNorm(spdim),nn.Linear(spdim,d))
            self.sp_to_pos=nn.Sequential(nn.Linear(4,d),nn.GELU(),nn.Linear(d,d))
            self.stuff_seed=nn.Parameter(torch.randn(2,d)*.02)
            self.stuff_ln=nn.LayerNorm(d,eps=1e-5)
        self.last_query_counts=[]

    def forward(self,geometry,anchor_source,clouds):
        c=self.c
        # A2 gfm_grid: parameter-free mean of normalized four-layer features.
        # Adapter parameters/order match the anchor baseline for seed parity.
        layers=geometry['features']
        if len(layers)!=4:raise ValueError('Exactly four frozen StreamVGGT taps required')
        mixed=sum(F.layer_norm(x.detach().float(),(c.feature_dim,)) for x in layers)/4
        b,t,p,_=mixed.shape;gh,gw=geometry['grid'];assert p==gh*gw
        if anchor_source.shape!=(b,t,c.tokens_per_frame):raise ValueError('Anchor source shape mismatch')
        n=c.tokens_per_frame
        memory=self.fusion_norm((self.geometry_input(mixed.flatten(0,1))+self.color_input(mixed.flatten(0,1)))/math.sqrt(2))
        # Geometry/color input names retained solely for identical parameter
        # schemas/initialization; both now form the direct-feature adapter.
        height,width=geometry['input_rgb'].shape[-2:]
        ids=anchor_source.detach().flatten(0,1)
        if (ids<0).any() or (ids>=height*width).any():raise ValueError('Source pixels outside Context RGB')
        xy=torch.stack(((ids%width+.5)*2/width-1,(ids//width+.5)*2/height-1),-1)
        grid=memory.transpose(1,2).reshape(b*t,c.object_dim,gh,gw)
        anchor_memory=F.grid_sample(grid,xy[:,:,None],align_corners=False,padding_mode='border')[:,:,:,0].transpose(1,2)
        if b!=1 or len(clouds)!=t:raise ValueError('One causal clip, one source cloud per frame')
        frames=[];supports=[];self.last_query_counts=[]
        # Decode each frame independently; a future frame with more regions
        # must not change the number of queries attending in an earlier frame.
        for j in range(t):
            frame_geometry=dict(geometry,input_rgb=geometry['input_rgb'][:,j:j+1])
            q,pos,counts=self.initialize_queries(memory[j:j+1],frame_geometry,[clouds[j]])
            self.last_query_counts.extend(counts);supports.append(self.last_query_support[0]);mem=memory[j:j+1];nq=q.shape[1]
            for layer in self.layers:
                if c.checkpoint_blocks and self.training and torch.is_grad_enabled():q=checkpoint(layer,q,mem,pos,use_reentrant=False)
                else:q=layer(q,mem,pos)
            logits=torch.einsum('bnd,bqd->bnq',F.normalize(self.anchor_projection(anchor_memory[j:j+1]),dim=-1),F.normalize(self.object_projection(q),dim=-1))*self.logit_scale.exp().clamp(max=100)
            # Same 21-row classifier schema/init; Thing queries use exactly
            # 18 Thing logits + no-object. Stuff seeds have fixed A2 roles.
            classes=self.classifier(q)
            classes=torch.cat((torch.full_like(classes[...,:2],-1e4),classes[...,2:]),-1)
            ns=counts[0]
            fixed=classes.new_full((1,2,21),-1e4);fixed[0,0,0]=0;fixed[0,1,1]=0
            classes=torch.cat((classes[:,:ns],fixed,classes[:,ns+2:]),1)
            frames.append((q,classes,logits,logits.sigmoid()))
        maxq=max(x[0].shape[1] for x in frames);outq=[];outclass=[];outlogit=[];outmember=[];valid=[]
        for q,classes,logits,mass in frames:
            count=q.shape[1];pad=maxq-count
            outq.append(F.pad(q,(0,0,0,pad)))
            filler=classes.new_full((1,pad,21),-1e4);filler[...,-1]=0
            outclass.append(torch.cat((classes,filler),1));outlogit.append(F.pad(logits,(0,pad),value=-1e4))
            outmember.append(F.pad(mass,(0,pad)))
            valid.append(torch.arange(maxq,device=memory.device)<count)
        membership=torch.stack(outmember,1)
        return dict(object_tokens=torch.stack(outq,1),class_logits=torch.stack(outclass,1),
            mask_logits=torch.stack(outlogit,1),token_membership=membership,query_support=supports,
            gaussian_membership=membership.repeat_interleave(c.children,dim=2),
            query_valid=torch.stack(valid)[None])

    def initialize_queries(self,memory,geometry,clouds):
        gh,gw=geometry['grid'];height,width=geometry['input_rgb'].shape[-2:];c=self.c;rows=[];positions=[];counts=[];self.last_query_support=[]
        for frame,cloud in enumerate(clouds):
            # Geometric/cloud assignment tensors are detached by reconstruction;
            # gather independent understanding descriptors with their true
            # source-to-point mapping, rather than nearest XYZ reassignment.
            source=cloud['source_indices'];pixel=source%(height*width)
            xy=torch.stack(((pixel%width+.5)*2/width-1,(pixel//width+.5)*2/height-1),-1)
            grid=memory[frame:frame+1].transpose(1,2).reshape(1,c.object_dim,gh,gw)
            samples=F.grid_sample(grid,xy[None,:,None],align_corners=False,padding_mode='border')[0,:,:,0].T
            point_features=scatter_mean(self.sp_input(samples),cloud['source_to_point'],len(cloud['points']))
            pooled=self.sp_pool(dict(cloud,features=point_features))
            number=pooled['query'].shape[1]
            self.last_query_support.append(dict(source_indices=source.detach(),source_superpoint_ids=pooled['source_superpoint_ids'].detach(),num_superpoints=number,stuff_indices=(number,number+1)))
            if number>512:raise ValueError('More than512 superpoints; refuse truncation')
            content=self.sp_to_query(pooled['query'][0])
            coords=torch.cat(((pooled['centers'][0]-cloud['origin'])/cloud['scale'],(pooled['radii'][0]/cloud['scale'])[:,None]),-1)
            position=self.sp_to_pos(coords.detach())
            # A2 actual AnchorBaselineCore.forward: stuff_ln(mean semantic
            # memory + stuff_seed). Adapt only the existing feature width and
            # per-frame causality; no learned fallback or Stuff position table.
            stuff=self.stuff_ln(memory[frame].mean(0)[None]+self.stuff_seed)
            rows.append(torch.cat((content,stuff),0))
            positions.append(torch.cat((position,torch.zeros_like(stuff)),0));counts.append(number)
        # Called on one causal frame: Q = SAM + XYZRGB uncovered regions + two Stuff.
        # Inter-frame padding happens only AFTER attention, in forward().
        if len(rows)!=1:raise ValueError('Initialize each causal frame separately')
        return torch.stack(rows),torch.stack(positions),counts

```

## additional_supervision.py

[原文件](training/source/streamid/additional_supervision.py)

```python
"""A2 causal render-pair enumeration and AnySplat MSE depth adaptation."""
import math
import torch
from torch.nn import functional as F


def context_render_pairs(contexts):
    return [(t,j) for t in range(contexts) for j in range(t+1)]


def historical_context_pairs(contexts):
    return [(t,j) for t,j in context_render_pairs(contexts) if j<t]


def context_depth_targets(geometry,image_size,detach=False):
    # Official AnySplat depth_dict['depth'] is the trainable predicted depth;
    # detach=False must preserve the reference-side student-depth gradient.
    depth=geometry['depth'].float()
    if detach:depth=depth.detach()
    confidence=geometry['depth_confidence'].detach().float()
    if depth.ndim!=5 or depth.shape[-1]!=1:raise ValueError('Expected B,T,H,W,1 predicted depth')
    if confidence.ndim==5 and confidence.shape[-1]==1:confidence=confidence[...,0]
    if confidence.shape!=depth.shape[:-1]:raise ValueError('Depth confidence shape mismatch')
    b,t,h,w,_=depth.shape
    depth=F.interpolate(depth.permute(0,1,4,2,3).flatten(0,1),size=(image_size,image_size),mode='bilinear',align_corners=False).reshape(b,t,1,image_size,image_size)
    confidence=F.interpolate(confidence.reshape(b*t,1,h,w),size=(image_size,image_size),mode='bilinear',align_corners=False).reshape_as(depth)
    return depth,confidence


def render_depth_consistency(rendered,reference,confidence,keep_fraction=.3,detach=False,
                             normalize_by_mean=False,use_alpha_mask=False,alpha=None,alpha_threshold=.05):
    """Official AnySplat F.mse_loss, optionally adapted via explicit switches.

    Defaults: no detach, no depth normalization, no alpha filter. Reference
    validity/confidence mask is nondifferentiable; reference DEPTH is not.
    User requests highest30%; official encoder uses >quantile(.3), i.e. ~70%.
    This adaptation selects ceil(valid_count*.3) per view with stable ties.
    Each scene-view returns one mean; caller averages three Context pairs.
    """
    if not 0<keep_fraction<=1:raise ValueError('Invalid depth confidence fraction')
    if not (rendered.shape==reference.shape==confidence.shape):raise ValueError('Depth shape mismatch')
    if use_alpha_mask and (alpha is None or alpha.shape!=rendered.shape):raise ValueError('Alpha mask requested without matching alpha')
    if not torch.isfinite(rendered).all():raise FloatingPointError('Nonfinite rendered depth')
    with torch.autocast(rendered.device.type,enabled=False):
        pred=rendered.float();ref=reference.float();conf=confidence.detach().float()
        if detach:ref=ref.detach()
        losses=[];valid_count=selected_count=used_count=0;ref_min=[];ref_max=[]
        for index,(p,r,c) in enumerate(zip(pred.flatten(0,1),ref.flatten(0,1),conf.flatten(0,1))):
            with torch.no_grad():
                valid=torch.isfinite(r)&(r>0)&torch.isfinite(c);count=int(valid.sum());valid_count+=count
                if count==0:raise ValueError('No valid reference depth; refuse skipped supervision')
                indices=valid.flatten().nonzero().flatten();number=max(1,math.ceil(count*keep_fraction))
                chosen=indices[torch.argsort(c.flatten()[indices],descending=True,stable=True)[:number]];selected_count+=number
                if use_alpha_mask:
                    a=alpha.detach().flatten(0,1)[index]
                    if not torch.isfinite(a).all():raise FloatingPointError('Nonfinite render alpha')
                    chosen=chosen[a.flatten()[chosen]>alpha_threshold]
                used_count+=len(chosen)
                if not len(chosen):raise ValueError('Empty optional alpha depth mask')
                ref_min.append(float(r.flatten()[chosen].min()));ref_max.append(float(r.flatten()[chosen].max()))
            residual_p=p.flatten()[chosen];residual_r=r.flatten()[chosen]
            if normalize_by_mean:
                # Compatibility switch, disabled for the official recipe.
                scale=r[valid].detach().mean().clamp_min(1e-6);residual_p=residual_p/scale;residual_r=residual_r/scale
            losses.append(F.mse_loss(residual_p,residual_r))
        loss=torch.stack(losses).mean()
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite depth consistency MSE')
    return loss,dict(reference_valid_pixels=valid_count,selected_pixels=selected_count,used_pixels=used_count,
                     selected_coverage=used_count/max(1,selected_count),reference_selected_min=min(ref_min),reference_selected_max=max(ref_max))

```

## model.py

[原文件](training/source/streamid/model.py)

```python
import torch
from torch import nn
from .reconstruction import Reconstruction
from .objects import Objects
from .identity import Identity,ObjectMemory,assign_words
from .explicit_identity import ExplicitIdentity
from .rendering import global_channels,context_mask_nms,assemble,panoptic
from .ome import ObjectMemoryExpansion,record_from_frame,decode_records


class Model(nn.Module):
    def __init__(self,c,backbone,renderer=None):
        super().__init__();self.c=c
        self.backbone=backbone;self.renderer=renderer
        self.reconstruction=Reconstruction(c);self.objects=Objects(c)
        legacy=Identity(c);self.identity=ExplicitIdentity(c,legacy.input_projection.state_dict());del legacy
        self.ome=ObjectMemoryExpansion(c)
        self.reset()

    def reset(self):
        self.backbone.reset()
        self.memory=ObjectMemory();self.scene_frames=[];self.scene_records=[];self.time=0

    def forward(self,images,streaming=False):
        geometry=self.backbone(images,streaming=streaming)
        reconstruction=self.reconstruction(geometry)
        return dict(geometry=geometry,**reconstruction,**self.objects(geometry,reconstruction['anchor_source'].detach(),reconstruction['object_superpoint_clouds']))

    @torch.no_grad()
    def step(self,image):
        if self.training: raise RuntimeError('Free-running step requires eval mode')
        if image.ndim!=4 or image.shape[0]!=1: raise ValueError('One RGB frame only, [1,3,H,W]')
        if self.renderer is None: raise RuntimeError('Mask visibility filtering requires the real renderer')
        result=self(image[:,None],streaming=True);c=self.c
        features=result['object_tokens'][0]
        p=result['class_logits'][0,0].softmax(-1)
        confidence,classes=p.max(-1)
        gs=result['gaussians'][:,0];membership=result['gaussian_membership'][:,0]
        geometry=result['geometry'];k=geometry['intrinsics'].clone()
        k[...,:2,:]*=c.image_size/c.backbone_size
        render=self.renderer(gs,membership,geometry['c2w'],k)
        meta=result['query_support'][0]
        thing_query=result['query_valid'][0,0].clone();thing_query[list(meta['stuff_indices'])]=False
        eligible,nms_scores=context_mask_nms(p,render['masks'][0,0],render['alpha'][0,0,0],thing_query,c.mask_nms_iou)
        local=assemble(render['masks'][0],render['alpha'][0],p,thing_query,meta['stuff_indices'],eligible)
        # Deduplicate and apply A2 competition-area pruning BEFORE ID assignment.
        things=local['kept'];active=things.clone();active[list(meta['stuff_indices'])]=True
        assignment_debug={}
        if getattr(self.identity,'is_explicit',False):
            output=self.identity.runtime(features[0,things],self.memory)
            ids=torch.full_like(classes,-1);chosen,assignment_debug=self.identity.assign(output,self.memory.used);ids[things]=chosen
            logits=features.new_full((1,len(classes),c.id_slots+1),-1e4);logits[...,-1]=0
            logits[0,things]=output['log_probs'].to(logits.dtype)
            assignment_debug['pNEW']=output['p_new'].detach().cpu().tolist()
        else:
            logits=features.new_full((1,len(classes),c.id_slots+1),-1e4);logits[...,-1]=0
            if self.memory.features:
                history,ht,hi,hv=self.memory.tensors()
                times=torch.full((1,len(classes)),self.time,device=image.device,dtype=torch.long)
                logits=self.identity(features,times,things[None],history,ht,hi,hv)
            ids=torch.full_like(classes,-1)
            ids[things]=assign_words(logits[0,things],self.memory.used,c.id_slots,c.id_threshold)
        new_count=len(set(ids[things].tolist())-self.memory.used)
        # No-object and Stuff never enter ordinary identity memory.
        # Vote only among Thing classes for assigned instance IDs.
        class_distribution=p[:,:20].clone();class_distribution[:,:2]=0
        # Keep the original Thing probabilities, including their noobj deficit.
        self.memory.append(features[0],ids,things,class_distribution,confidence,self.time)
        channels=global_channels(membership[0],classes,ids,c.id_slots,active)[None]
        # Keep each emitted frame immutable; OME updates functional scene records.
        frame=dict(gaussians=gs.detach().clone(),channels=channels.detach().clone(),
            tokens=result['tokens'][:,0].detach().clone(),ids=ids.detach().clone())
        record=record_from_frame(result,0,channels[0],c.children,c.ome_median_iterations)
        self.scene_records,_,self.ome_stats=self.ome.append(self.scene_records,record,self.reconstruction)
        self.scene_frames.append(frame);self.time+=1
        online_scene=self.scene()
        online=self.renderer(online_scene['gaussians'],online_scene['channels'],geometry['c2w'],k)
        online_prediction=panoptic(online['masks'][0],self.memory,c.id_slots,alpha=online['alpha'][0])
        return dict(result,assignment_debug=assignment_debug,ome_stats=dict(self.ome_stats),local_render=render,local_prediction=local,online_render=online,online_prediction=online_prediction,global_ids=ids,id_logits=logits,valid_queries=active,
            num_new_instances=new_count,num_active_global_ids=len(self.memory.used))

    def scene(self):
        if not self.scene_records:raise ValueError('Scene is empty')
        return decode_records(self.reconstruction,self.scene_records,self.c.children)

    def training_scenes(self,result,channels):
        """Return immutable causal scene snapshots, before each future update.

        Snapshots are decoded immediately after each append. Re-rendering an
        earlier Online Context from final records would leak future updates.
        training.step separately re-renders historical observations as an
        auxiliary loss; it never replaces these saved Online snapshots.
        """
        records=[];scenes=[];statistics=[];k=self.c.tokens_per_frame*self.c.children
        for t in range(result['tokens'].shape[1]):
            current=record_from_frame(result,t,channels[0,t*k:(t+1)*k],self.c.children,self.c.ome_median_iterations)
            records,_,stats=self.ome.append(records,current,self.reconstruction)
            scene=decode_records(self.reconstruction,records,self.c.children)
            assert scene['num_tokens']==(t+1)*self.c.tokens_per_frame,'Every frame must append ALL1024 tokens once'
            scenes.append(scene);statistics.append(stats)
        metrics={key:sum(s[key] for s in statistics) for key in statistics[0]}
        metrics['scene_tokens']=scenes[-1]['num_tokens']
        return scenes,metrics

```

## training.py

[原文件](training/source/streamid/training.py)

```python
import math,time
import torch
from torch.nn import functional as F
from .cameras import render_camera_gauge
from .losses import understanding_loss,teacher_forced_scene
from .logging import identity_accuracy
from .rendering import context_mask_nms,assemble


from .recipe import ssim_loss,schedule,geometry_terms
from .additional_supervision import context_depth_targets,render_depth_consistency,context_render_pairs


def global_mask_loss(pred,semantic,instance,mapping,slots):
    seen=torch.tensor(list(mapping),device=instance.device)
    valid=(semantic<20)&((semantic<2)|torch.isin(instance,seen))
    bce=dice=pred.sum()*0;count=0
    channels=[(slots+cls,(semantic==cls)) for cls in (0,1)]
    channels += [(word,(instance==raw)&(semantic>=2)) for raw,word in mapping.items()]
    for channel,target in channels:
        if not (target&valid).any() or not valid.any():continue
        p=pred[:,channel][valid].clamp(1e-6,1-1e-6);y=target[valid].float()
        with torch.autocast(p.device.type,enabled=False):
            bce=bce+F.binary_cross_entropy(p.float(),y.float())
        dice=dice+1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1);count+=1
    return bce/max(1,count),dice/max(1,count)



def clip_training_gradients(model):
    if model.c.isolate_understanding:
        reconstruction=[p for module in (model.reconstruction,model.backbone,model.ome) for p in module.parameters() if p.requires_grad]
        understanding=[p for module in (model.objects,model.identity) for p in module.parameters() if p.requires_grad]
        return {'clip/reconstruction_pre_norm':float(torch.nn.utils.clip_grad_norm_(reconstruction,1.)),
                'clip/understanding_pre_norm':float(torch.nn.utils.clip_grad_norm_(understanding,1.))}
    return {'clip/total_pre_norm':float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.))}


def step(model,batch,optimizer,perceptual=None,update=True,gradient_sync=None,update_index=0,total_updates=4172,rgb_gradient_audit=False):
    """Causal prefix Context RGB/global masks, local masks, final Novel2.

    GT poses are exclusively a render-camera conversion input. Generation only
    receives batch.inputs.images. No target RGB enters the backbone.
    """
    c=model.c;truth=batch['supervision'];images=batch['inputs']['images'][None]
    n=c.context_views;v=c.novel_views
    if images.shape[1]!=n:raise ValueError('Exactly two ordered Context observations')
    weights=schedule(update_index,total_updates)
    if optimizer is not None:
        for group in optimizer.param_groups:group['lr']=weights['lr']*group.get('lr_scale',1.)
    if c.lpips_weight and perceptual is None:raise ValueError('Configured LPIPS requires verified local weights')
    tick=time.perf_counter()
    if optimizer is not None:optimizer.zero_grad(set_to_none=True)
    if images.is_cuda:torch.cuda.reset_peak_memory_stats(images.device)
    with torch.autocast(images.device.type,dtype=torch.bfloat16,enabled=images.is_cuda):
        result=model(images)
        # Local supervision uses the current predicted camera, without frame duplication.
        geometry=result['geometry'];k=geometry['intrinsics'].clone()
        k[...,:2,:]*=c.image_size/c.backbone_size
        local_truth=dict(c2w=geometry['c2w'][0].detach(),k=k[0].detach(),semantic=truth['semantic'][:n],instance=truth['instance'][:n])
        losses,diagnostic=understanding_loss(model,result,local_truth,model.renderer)
        gs,channels=teacher_forced_scene(result,diagnostic,c.id_slots)
        scenes,ome_metrics=model.training_scenes(result,channels)
        gs,channels=scenes[-1]['gaussians'],scenes[-1]['channels']
        try:
            target_cameras,gauge=render_camera_gauge(geometry['c2w'][0],truth['c2w'][:n],truth['c2w'][n:])
        except ValueError as error:
            # The caller persists this small payload without saving images or a training graph.
            error.camera_diagnostic=dict(pred_context=geometry['c2w'][0].detach().float().cpu().tolist(),
                gt_context=truth['c2w'][:n].detach().float().cpu().tolist(),
                gt_render=truth['c2w'][n:].detach().float().cpu().tolist(),metadata=batch.get('metadata'))
            raise
        target_k=torch.zeros((v,3,3),device=images.device)
        vectors=truth['intrinsics'][n:]
        target_k[:,0,0]=vectors[:,0];target_k[:,1,1]=vectors[:,1]
        target_k[:,0,2]=vectors[:,2];target_k[:,1,2]=vectors[:,3];target_k[:,2,2]=1
        mask_options={'detach_geometry_for_masks':True} if c.isolate_understanding else {}
        novel=model.renderer(gs,channels,target_cameras[None],target_k[None],**mask_options)
        # S2Tok-inspired pair adaptation: prefix0->Context0;
        # prefix1->Context0,Context1,Novel0,Novel1. Equal pair weights.
        pairs=context_render_pairs(n);context_pairs=[];contexts=[];history=[];global_context_terms=[]
        for t,j in pairs:
            scene=scenes[t]
            rendered=model.renderer(scene['gaussians'],scene['channels'],geometry['c2w'][:,j:j+1],k[:,j:j+1],**mask_options)
            context_pairs.append(rendered)
            if j==t:contexts.append(rendered)
            else:history.append(rendered)
            if t>0: # prefix0/current local mask is already supervised; do not duplicate it
                seen={int(i) for row in diagnostic['matches'][:t+1] for i in row['matched_ids'].tolist() if i>0}
                prefix_map={raw:word for raw,word in diagnostic['id']['mapping'].items() if raw in seen}
                global_context_terms.append(global_mask_loss(rendered['masks'][0],truth['semantic'][j:j+1],truth['instance'][j:j+1],prefix_map,c.id_slots))
        history_pairs=[(t,j) for t,j in pairs if j<t]
        if c.render_depth_loss_type!='MSE':raise ValueError('Only official MSE recipe is implemented')
        reference_depth,depth_confidence=context_depth_targets(geometry,c.image_size,detach=c.render_depth_detach)
        depth_terms=[];depth_audits=[]
        for (_,j),render in zip(pairs,context_pairs):
            term,audit=render_depth_consistency(render['depth'],reference_depth[:,j:j+1],depth_confidence[:,j:j+1],
                c.render_depth_keep_fraction,detach=c.render_depth_detach,normalize_by_mean=c.render_depth_normalize_by_mean,
                use_alpha_mask=c.render_depth_use_alpha_mask,alpha=render['alpha'],alpha_threshold=c.alpha_threshold)
            depth_terms.append(term);depth_audits.append(audit)
        render_depth=torch.stack(depth_terms).mean()
        history_depth=torch.stack([term for (t,j),term in zip(pairs,depth_terms) if j<t]).mean() if history else gs.sum()*0
        context={key:torch.cat([r[key] for r in contexts],1) for key in contexts[0]}
        gb=torch.stack([x[0] for x in global_context_terms]).mean() if global_context_terms else channels.sum()*0
        gd=torch.stack([x[1] for x in global_context_terms]).mean() if global_context_terms else channels.sum()*0
        rgb=torch.cat([r['rgb'] for r in context_pairs]+[novel['rgb']],1).clamp(0,1)
        target=torch.cat([truth['rgb'][j:j+1] for _,j in pairs]+[truth['rgb'][n:]],0)[None]
        l1=(rgb-target).abs().mean();ssim=ssim_loss(rgb.flatten(0,1),target.flatten(0,1))
        with torch.autocast(images.device.type,enabled=False):
            lp=perceptual(rgb.flatten(0,1).float()*2-1,target.flatten(0,1).float()*2-1).mean() if perceptual is not None and weights['lpips'] else l1*0
        history_rgb_loss=(torch.cat([r['rgb'] for r in history],1).clamp(0,1)-torch.stack([truth['rgb'][j] for _,j in history_pairs])[None]).abs().mean() if history else l1*0
        opacity=F.relu(math.log(.1)-gs[...,3].clamp_min(1e-8).log()).mean()
        chamfer,visibility=geometry_terms(gs,geometry,weights['chamfer']>0)
        reconstruction=l1+c.ssim_weight*ssim+weights['lpips']*lp+weights['opacity']*opacity+weights['chamfer']*chamfer+visibility
        reconstruction=reconstruction+c.render_depth_weight*render_depth
        distill_depth=geometry['distill_depth'];distill_camera=geometry['distill_camera']
        reconstruction=reconstruction+.1*distill_depth+10.*distill_camera
        nb,nd=global_mask_loss(novel['masks'][0],truth['semantic'][n:],truth['instance'][n:],diagnostic['id']['mapping'],c.id_slots)
        total=reconstruction+losses['total']+c.lambda_mask*(c.novel_mask_weight*(c.mask_bce_weight*nb+c.mask_dice_weight*nd)+c.global_mask_weight*(c.mask_bce_weight*gb+c.mask_dice_weight*gd))
    if not torch.isfinite(total):raise FloatingPointError('Nonfinite training loss')
    rgb_gradient_metrics={}
    if rgb_gradient_audit:
        isolated=[p for module in (model.reconstruction,model.backbone,model.ome) for p in module.parameters() if p.requires_grad]
        understanding_total=losses['total']+c.lambda_mask*(c.novel_mask_weight*(c.mask_bce_weight*nb+c.mask_dice_weight*nd)+c.global_mask_weight*(c.mask_bce_weight*gb+c.mask_dice_weight*gd))
        isolation_grads=torch.autograd.grad(understanding_total,isolated,retain_graph=True,allow_unused=True)
        assert all(g is None or not bool(g.detach().abs().sum()>0) for g in isolation_grads),'Understanding gradient reached reconstruction/camera/depth'
        rgb_gradient_metrics['audit/understanding_reconstruction_gradient_absent']=1.
        del isolation_grads
        extra=l1+c.ssim_weight*ssim+weights['lpips']*lp+c.render_depth_weight*render_depth
        up=[p for module in (model.objects,model.identity) for p in module.parameters() if p.requires_grad]
        ug=torch.autograd.grad(extra,up,retain_graph=True,allow_unused=True)
        assert all(g is None or not bool(g.detach().abs().sum()>0) for g in ug),'Extra reconstruction loss leaked to understanding'
        rgb_gradient_metrics['audit/extra_understanding_gradient_absent']=1.
        del ug
        for name,term in [('render_depth',render_depth),('history_context',history_rgb_loss)]:
            params=[p for p in model.reconstruction.parameters() if p.requires_grad]
            grads=torch.autograd.grad(term,params,retain_graph=True,allow_unused=True)
            magnitude=sum(float(g.detach().float().abs().sum()) for g in grads if g is not None)
            assert magnitude>0 and math.isfinite(magnitude),'No finite reconstruction gradient: '+name
            rgb_gradient_metrics['audit/'+name+'_reconstruction_gradient_L1']=magnitude
            del grads
        # Reference-side gradient proves official detach=False, independently
        # from the rendered-depth path. Log raw and weighted actual GPU scales.
        if not c.render_depth_detach:
            reference_grad=torch.autograd.grad(render_depth,reference_depth,retain_graph=True)[0]
            norm=reference_grad.detach().float().norm()
            assert torch.isfinite(norm) and norm>0,'Depth reference side has no gradient'
            rgb_gradient_metrics['audit/depth_reference_grad_L2']=float(norm)
            rgb_gradient_metrics['audit/depth_reference_weighted_grad_L2']=float(norm*c.render_depth_weight)
            del reference_grad
        probes=list(model.reconstruction.geometry_head.parameters())
        for name,term,weight in [('RGB_L1',l1,1.),('depth_MSE',render_depth,c.render_depth_weight)]:
            grads=torch.autograd.grad(term,probes,retain_graph=True,allow_unused=True)
            norm=torch.stack([g.detach().float().square().sum() for g in grads if g is not None]).sum().sqrt()
            assert torch.isfinite(norm) and norm>0,'No finite geometry-head gradient for '+name
            rgb_gradient_metrics['audit/'+name+'_geometry_head_grad_L2']=float(norm)
            rgb_gradient_metrics['audit/'+name+'_weighted_geometry_head_grad_L2']=float(norm*weight)
            del grads
        mask_parameters=list(model.objects.anchor_projection.parameters())+list(model.objects.object_projection.parameters())
        mask_grads=torch.autograd.grad(losses['mask_bce']+losses['mask_dice'],mask_parameters,retain_graph=True,allow_unused=True)
        assert any(g is not None and bool(g.detach().abs().sum()>0) for g in mask_grads),'No membership learning gradient'
        rgb_gradient_metrics['audit/membership_gradients_present']=1.
        del mask_grads
        for name in ('student_camera','student_depth'):
            params=[p for p in getattr(model.backbone,name).parameters() if p.requires_grad]
            grads=torch.autograd.grad(l1,params,retain_graph=True,allow_unused=True)
            norm=sum(g.detach().float().square().sum() for g in grads if g is not None).sqrt()
            if not torch.isfinite(norm) or norm<=0:raise RuntimeError('No finite RGB gradient to '+name)
            rgb_gradient_metrics['audit/rgb_grad_'+name]=float(norm)
            del grads
    if rgb_gradient_audit:
        rgb_gradient_metrics['audit/rgb_grad_ome']=0.
        rgb_gradient_metrics['audit/rgb_grad_gs_group_encoder']=0.
        if ome_metrics['matched_tokens']>0:
            named=list(model.ome.named_parameters())
            grads=torch.autograd.grad(l1,[p for _,p in named],retain_graph=True,allow_unused=True)
            finite=[g.detach().float().square().sum() for g in grads if g is not None]
            norm=torch.stack(finite).sum().sqrt() if finite else l1.new_zeros(())
            group=[g.detach().float().square().sum() for (name,_),g in zip(named,grads) if name.startswith('group_encoder.') and g is not None]
            gn=torch.stack(group).sum().sqrt() if group else l1.new_zeros(())
            assert torch.isfinite(norm) and norm>0 and torch.isfinite(gn) and gn>0,'Matched OME must learn from RGB including GroupEncoder'
            rgb_gradient_metrics['audit/rgb_grad_ome']=float(norm)
            rgb_gradient_metrics['audit/rgb_grad_gs_group_encoder']=float(gn)
            del grads
    gradient_norms={};clip_metrics={}
    if update:
        total.backward()
        if gradient_sync is not None:gradient_sync()
        for name,p in model.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():raise FloatingPointError('Nonfinite gradient: '+name)
        for family in ('reconstruction','objects','identity','backbone','ome'):
            norms=[p.grad.detach().float().norm() for p in getattr(model,family).parameters() if p.grad is not None]
            gradient_norms['grad/'+family]=float(torch.stack(norms).norm()) if norms else 0.
        group=[p.grad.detach().float().norm() for p in model.ome.group_encoder.parameters() if p.grad is not None]
        gradient_norms['grad/ome_group_encoder']=float(torch.stack(group).norm()) if group else 0.
        clip_metrics=clip_training_gradients(model)
        optimizer.step()
    with torch.no_grad():
        online_rgb=torch.cat((context['rgb'],novel['rgb']),1).clamp(0,1)
        per_view=-10*(online_rgb-truth['rgb'][None]).square().flatten(2).mean(-1).clamp_min(1e-12).log10()
        row={'loss/render_depth_context':float(render_depth),'loss/render_depth_history_diagnostic':float(history_depth),
            'loss/history_context_l1_diagnostic':float(history_rgb_loss),'loss/rgb_l1':float(l1),'loss/rgb_ssim':float(ssim),'loss/rgb_lpips':float(lp),
            'supervision/history_pairs':len(history_pairs),'supervision/RGB_pairs':len(pairs)+v,
            'supervision/depth_pairs':len(depth_terms),'supervision/global_context_mask_pairs':len(global_context_terms),
            'supervision/depth_selected_pixels':sum(a['selected_pixels'] for a in depth_audits),
            'supervision/depth_used_pixels':sum(a['used_pixels'] for a in depth_audits),
            'supervision/depth_selected_coverage':sum(a['used_pixels'] for a in depth_audits)/max(1,sum(a['selected_pixels'] for a in depth_audits)),
            'supervision/depth_reference_min':min(a['reference_selected_min'] for a in depth_audits),
            'supervision/depth_reference_max':max(a['reference_selected_max'] for a in depth_audits),
            'loss/depth_distillation' :float(distill_depth),'loss/camera_distillation':float(distill_camera),'geometry/fov_min':float(geometry['camera'][...,7:].min()),'geometry/fov_max':float(geometry['camera'][...,7:].max()),'geometry/focal_min':float(geometry['intrinsics'][...,:2,:2].diagonal(dim1=-2,dim2=-1).min()),'geometry/depth_median':float(geometry['depth'].median()),'recipe/geometry_lr':weights['lr']*.1,'recipe/lr':weights['lr'],'recipe/lpips_weight':weights['lpips'],'recipe/chamfer_weight':weights['chamfer'],'loss/chamfer':float(chamfer),'loss/visibility':float(visibility),'loss/total':float(total),'loss/reconstruction':float(reconstruction),
            **{'loss/'+key:float(value) for key,value in losses.items() if key!='total'},
            'loss/causal_global_mask_bce_teacher_forced':float(gb),'loss/causal_global_mask_dice_teacher_forced':float(gd),'loss/novel_mask_bce_teacher_forced':float(nb),'loss/novel_mask_dice_teacher_forced':float(nd),
            'rec/context_psnr':float(per_view[:,:n].mean()),'rec/novel_psnr':float(per_view[:,n:].mean()),
            'memory/num_reconstruction_tokens':n*c.tokens_per_frame,'memory/num_gaussians':gs.shape[1],
            'memory/num_historical_object_tokens':sum(int(row['thing_valid'].sum()) for row in diagnostic['matches']),
            'memory/kv_cache_size':model.backbone.cache_bytes(),
            'runtime/peak_gpu_memory':torch.cuda.max_memory_allocated(images.device) if images.is_cuda else 0,
            'runtime/peak_reserved_gpu_memory':torch.cuda.max_memory_reserved(images.device) if images.is_cuda else 0,
            'runtime/train_step_time':time.perf_counter()-tick,
            'camera/render_only_scale':float(gauge['scale']),
            'camera/context_translation_relative_rmse':float(gauge['context_translation_relative_rmse']),
            'camera/context_translation_rmse':float(gauge['context_translation_rmse']),
            'camera/context_trajectory_cosine':float(gauge['context_trajectory_cosine']),
            'camera/legacy_signed_ls_scale':float(gauge['legacy_signed_ls_scale']),
            'camera/context_pose_direction_inconsistent':float(gauge['context_pose_direction_inconsistent']),
            'camera/context_rotation_error_degrees_mean':float(gauge['context_rotation_error_degrees_mean'])}
        ious=[];correct=positive_count=effective=unsupported=0;void_pixels=fg_pixels=0
        for t,match in enumerate(diagnostic['matches']):
            pred=diagnostic['renders'][t]['masks'][0,0];a=diagnostic['renders'][t]['alpha'][0,0,0]
            ps=result['class_logits'][0,t].softmax(-1);meta=result['query_support'][t]
            keep,_=context_mask_nms(ps,pred,a,match['thing_query'],c.mask_nms_iou)
            assembled=assemble(pred[None],a[None,None],ps,match['thing_query'],meta['stuff_indices'],keep)
            effective+=int(assembled['kept'].sum());unsupported+=match['unsupported_GT_count']
            qi=match['positive_queries'];ki=match['positive_gt_columns']
            if len(qi):
                pm=(pred[qi]>=.5)&(a>.05);gt=match['gt']['masks'][ki].bool();valid=match['gt']['valid']
                ious.extend((((pm & gt)&valid).flatten(1).sum(-1)/((pm|gt)&valid).flatten(1).sum(-1).clamp_min(1)).tolist())
                positive_count+=len(qi);correct+=int((ps[qi].argmax(-1)==match['labels'][qi]).sum())
            fg=(truth['semantic'][t]>=2)&(truth['semantic'][t]<20)&(truth['instance'][t]>0)
            fg_pixels+=int(fg.sum());void_pixels+=int((fg&(assembled['semantic'][0]==255)).sum())
        row.update({'diagnostic/local_mask_iou':sum(ious)/len(ious) if ious else 0.,
            'diagnostic/matched_query_class_correct':correct,'diagnostic/matched_query_count':positive_count,
            'diagnostic/matched_query_class_accuracy':correct/max(1,positive_count),
            'diagnostic/effective_Thing_queries':effective/n,'diagnostic/unsupported_GT_count':unsupported,
            'diagnostic/local_foreground_void_pixels':void_pixels,'diagnostic/local_foreground_pixels':fg_pixels,
            'diagnostic/local_foreground_void_fraction':void_pixels/max(1,fg_pixels)})
        row.update(identity_accuracy(diagnostic['id']['logits'],diagnostic['id']['targets'],diagnostic['id']['eligible'],c.id_slots))
        id_info=diagnostic['id'];eligible=id_info['eligible'];target_ids=id_info['targets'];pred_ids=id_info['logits'].argmax(-1)
        for label,mask in [('existing',eligible&(target_ids!=c.id_slots)),('new',eligible&(target_ids==c.id_slots))]:
            row['id/'+label+'_count']=int(mask.sum());row['id/'+label+'_correct']=int(((pred_ids==target_ids)&mask).sum())
        if getattr(model.identity,'is_explicit',False):
            pnew=id_info['logits'][...,-1].exp();oldword=id_info['logits'][...,:c.id_slots].argmax(-1)
            calibrated=torch.where(pnew>model.identity.threshold,torch.full_like(oldword,c.id_slots),oldword)
            row['id/NEW_threshold']=model.identity.threshold
            row['id/threshold_is_fixed']=1.
            for label,mask in [('existing',eligible&(target_ids!=c.id_slots)),('new',eligible&(target_ids==c.id_slots))]:
                row['id/fixed_teacher_forced_'+label+'_accuracy']=float((calibrated[mask]==target_ids[mask]).float().mean()) if mask.any() else None
            row['id/teacher_forced_pNEW_mean']=float(pnew[eligible].mean()) if eligible.any() else None
            old=eligible&(target_ids!=c.id_slots);new=eligible&(target_ids==c.id_slots)
            row['id/fixed_teacher_forced_existing_to_NEW_FPR']=float((pnew[old]>model.identity.threshold).float().mean()) if old.any() else None
            for label,mask in [('old',old),('new',new)]:
                row['id/teacher_forced_pNEW_'+label+'_mean']=float(pnew[mask].mean()) if mask.any() else None

        row.update({'ome/'+key:value for key,value in ome_metrics.items()})
        row.update(gradient_norms);row.update(clip_metrics);row.update(rgb_gradient_metrics)
        row['understanding/object_queries']=float(result['query_valid'].sum(-1).float().mean())
        row['understanding/mean_superpoint_queries']=sum(model.objects.last_query_counts)/len(model.objects.last_query_counts)
    return row,dict(result=result,diagnostic=diagnostic,novel=novel,context=context,history=history,history_pairs=history_pairs,context_pairs=context_pairs,render_pairs=pairs,rgb_pairs=rgb,target_pairs=target,depth_loss=render_depth,global_context_loss=(gb,gd),gauge=gauge)

```

## evaluation_cameras.py

[原文件](training/source/streamid/evaluation_cameras.py)

```python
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

```

## evaluation.py

[原文件](training/source/streamid/evaluation.py)

```python
"""Internal 1625-window validation uses causal Online Context + final Novel."""
import torch
from .evaluation_cameras import evaluation_render_cameras
from .rendering import panoptic
from .diagnostics import diagnose_frames,foreground_void
from .metrics import SegmentationMetrics
from .recipe import ssim_loss


@torch.no_grad()
def evaluate(model,batch,perceptual=None,visual_directory=None,camera_protocol=None):
    was_training=model.training;model.eval();model.reset();c=model.c;truth=batch['supervision'];n=c.context_views
    frames=[model.step(image[None]) for image in batch['inputs']['images']];scene=model.scene()
    cameras=torch.cat([f['geometry']['c2w'] for f in frames],1)
    vectors=truth['intrinsics'];gt_k=torch.zeros(len(vectors),3,3,device=cameras.device)
    gt_k[:,0,0]=vectors[:,0];gt_k[:,1,1]=vectors[:,1];gt_k[:,0,2]=vectors[:,2];gt_k[:,1,2]=vectors[:,3];gt_k[:,2,2]=1
    all_cameras,all_k,gauge=evaluation_render_cameras(model,frames,truth['rgb'],range(n),range(n,n+c.novel_views),camera_protocol,truth['c2w'],gt_k)
    target_cameras=all_cameras[n:];k=all_k[n:]
    novel=model.renderer(scene['gaussians'],scene['channels'],target_cameras[None],k[None])
    npred=panoptic(novel['masks'][0],model.memory,c.id_slots,alpha=novel['alpha'][0])
    rgb=torch.cat([f['online_render']['rgb'] for f in frames]+[novel['rgb']],1).clamp(0,1)
    sem=torch.cat([f['online_prediction']['semantic'] for f in frames]+[npred['semantic']],0)
    ids=torch.cat([f['online_prediction']['instance'] for f in frames]+[npred['instance']],0)
    d=diagnose_frames(model,frames,truth['semantic'][:n],truth['instance'][:n])
    rows={'camera/render_only_scale':float(gauge['scale']),
        'camera/predicted_target_RGB_camera_only':float(gauge['uses_target_RGB_for_camera']),'camera/GT_camera_used':float(gauge['uses_GT']),
        'camera/repeated_Context_consistent':float(gauge['repeated_Context_consistent']),
        'diagnostic/local_mask_iou':d['local_mask_iou_sum']/max(1,d['local_mask_iou_count']),
        'diagnostic/matched_query_class_accuracy':d['matched_query_class_correct']/max(1,d['matched_query_count']),
        'diagnostic/effective_Thing_queries':d['effective_Thing_queries']/n,
        'diagnostic/id_teacher_forced_accuracy':d['id_teacher_forced_correct']/max(1,d['id_teacher_forced_count']),
        'id/num_active_global_ids':len(model.memory.used)}
    scores={word+1:float(v.max()/v.sum().clamp_min(1e-8)) for word,v in model.memory.class_votes.items()}
    for name,positions in [('context',slice(0,n)),('novel',slice(n,n+c.novel_views))]:
        m=SegmentationMetrics();m.add(sem[positions],ids[positions],truth['semantic'][positions],truth['instance'][positions],scores,{})
        metrics=m.result()
        for key,source in [('miou','semantic_mIoU'),('pq','panoptic_PQ'),('ap50','AP50')]:rows['und/'+name+'_'+key]=metrics[source]
        pred,gt=rgb[:,positions],truth['rgb'][positions][None]
        rows['rec/'+name+'_psnr']=float((-10*(pred-gt).square().flatten(2).mean(-1).clamp_min(1e-12).log10()).mean())
        rows['rec/'+name+'_ssim']=float(1-2*ssim_loss(pred.flatten(0,1),gt.flatten(0,1)))
        fv=foreground_void(sem[positions],truth['semantic'][positions],truth['instance'][positions])
        rows['diagnostic/'+name+'_foreground_void_fraction']=fv['foreground_void_pixels']/max(1,fv['foreground_pixels'])
    if visual_directory is not None:
        from pathlib import Path
        import numpy as np
        from PIL import Image
        directory=Path(visual_directory);directory.mkdir(parents=True,exist_ok=True)
        for j in range(len(sem)):
            Image.fromarray((rgb[0,j].permute(1,2,0).cpu().numpy()*255).astype(np.uint8)).save(directory/f'{j}_rgb.png')
            np.savez_compressed(directory/f'{j}_labels.npz',semantic=sem[j].cpu().numpy(),instance=ids[j].cpu().numpy())
    model.reset();model.train(was_training);return rows

```

## explicit_identity.py

[原文件](training/source/streamid/explicit_identity.py)

```python
"""Trainable explicit word transfer; GT words only in training_clip.

Runtime association and assignment inherit the implementation verified in89402.
Fresh projection matches baseline seed42; fresh gate starts at NEW prior0.1.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .explicit_runtime import RuntimeTransfer
from .identity import teacher_labels

class ExplicitIdentity(RuntimeTransfer):
    is_explicit=True
    def __init__(self,c,initial_projection):
        nn.Module.__init__(self);self.c=c;self.slots=c.id_slots;self.threshold=c.id_new_threshold
        # Preserve baseline RNG state after constructing the original modules.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261204)
            self.projection=nn.Sequential(nn.LayerNorm(c.object_dim),nn.Linear(c.object_dim,c.id_feature_dim))
            self.log_scale=nn.Parameter(torch.tensor(math.log(1/.07)))
            self.new_gate=nn.Sequential(nn.Linear(6,32),nn.GELU(),nn.Linear(32,1))
            nn.init.zeros_(self.new_gate[-1].weight);nn.init.constant_(self.new_gate[-1].bias,math.log(.1/.9))
        self.projection.load_state_dict(initial_projection,strict=True)

    def associate(self,unknown,history_features,history_ids):
        with torch.autocast(unknown.device.type,enabled=False):
            return super().associate(unknown.float(),history_features.float(),history_ids)

    def forward(self,unknown,unknown_times,unknown_valid,history,history_times,history_ids,history_valid):
        if unknown.shape[:2]!=unknown_valid.shape or history.shape[:2]!=history_valid.shape:
            raise ValueError('Expected matched feature/valid dimensions')
        rows=[]
        for t in range(len(unknown)):
            valid=history_valid & (history_times<unknown_times[t,0])
            rows.append(self.associate(unknown[t],history[valid],history_ids[valid])['log_probs'])
        # Empty history still participates consistently in distributed grad sync.
        zero=sum(p.sum()*0 for p in self.parameters())
        return torch.stack(rows)+zero

    def training_clip(self,features,gt_ids,valid,generator=None):
        if features.shape[:2]!=gt_ids.shape or valid.shape!=gt_ids.shape:
            raise ValueError('Expected [T,Q,D] and matched [T,Q] GT IDs/valid')
        memory,target,mapping=teacher_labels(gt_ids,valid,self.slots,generator)
        times=torch.arange(len(features),device=features.device)[:,None].expand_as(gt_ids)
        logits=self(features,times,valid,features,times,memory,valid)
        eligible=valid.clone();eligible[0]=False;zero=logits.sum()*0
        nll=F.nll_loss(logits[eligible],target[eligible]) if eligible.any() else zero
        old=eligible&(target!=self.slots);new=eligible&(target==self.slots)
        if old.any():
            conditional=logits[...,:self.slots].log_softmax(-1)
            per=-conditional[old].gather(1,target[old][:,None]).squeeze(-1)
            association=torch.stack([per[gt_ids[old]==raw].mean() for raw in gt_ids[old].unique()]).mean()
        else:association=zero
        # Balanced original gate supervision; no GT fed to free-running runtime.
        gate_logit=logits[...,-1]-torch.logsumexp(logits[...,:self.slots],-1)
        parts=[]
        if old.any():parts.append(F.binary_cross_entropy_with_logits(gate_logit[old],torch.zeros_like(gate_logit[old])))
        if new.any():parts.append(F.binary_cross_entropy_with_logits(gate_logit[new],torch.ones_like(gate_logit[new])))
        gate=torch.stack(parts).mean() if parts else zero
        loss=nll+self.c.id_association_weight*association+self.c.id_gate_weight*gate
        return dict(logits=logits,loss=loss,targets=target,memory_ids=memory,mapping=mapping,eligible=eligible,
            id_nll=nll,id_association=association,id_new_gate_bce=gate)

```

## explicit_runtime.py

[原文件](training/source/streamid/explicit_runtime.py)

```python
"""Frozen explicit association head for arbitrary predicted streaming histories."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class RuntimeTransfer(nn.Module):
    def __init__(self,state,threshold,slots=256):
        super().__init__();d=state['projection.1.weight'].shape[1];p=state['projection.1.weight'].shape[0]
        self.projection=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,p));self.log_scale=nn.Parameter(torch.tensor(0.))
        self.new_gate=nn.Sequential(nn.Linear(6,32),nn.GELU(),nn.Linear(32,1));self.slots=slots;self.threshold=float(threshold)
        self.load_state_dict(state,strict=True);self.eval().requires_grad_(False)

    def associate(self,unknown,history_features,history_ids):
        n=len(unknown);lp=unknown.new_full((n,self.slots+1),-1e4,dtype=torch.float32)
        if not len(history_ids):
            lp[:,-1]=0
            return dict(log_probs=lp,words=history_ids.unique(),p_new=lp.new_ones(n),old_prob=lp.new_zeros(n,0),cos=lp.new_zeros(n,0))
        if ((history_ids<0)|(history_ids>=self.slots)).any():raise ValueError('Invalid predicted history word')
        if n==0:
            words=history_ids.unique(sorted=True);empty=lp.new_empty(0,len(words))
            return dict(log_probs=lp,words=words,p_new=lp.new_empty(0),old_prob=empty,cos=empty)
        q=self.projection(unknown.float());h=self.projection(history_features.float());words=history_ids.unique(sorted=True)
        prototypes=torch.stack([h[history_ids==w].mean(0) for w in words]);cos=F.normalize(q,dim=-1)@F.normalize(prototypes,dim=-1).T
        old_logp=(cos*self.log_scale.exp().clamp(1.,100.)).log_softmax(-1);weights=old_logp.exp()
        first=cos.max(-1).values;second=cos.topk(2,-1).values[:,-1] if len(words)>1 else torch.full_like(first,-1.)
        entropy=-(weights*old_logp).sum(-1)/math.log(max(2,len(words)))
        x=torch.stack((first,first-second,cos.mean(-1),cos.std(-1,unbiased=False),entropy,torch.full_like(first,math.log1p(len(words)))),-1)
        logit=self.new_gate(x).squeeze(-1);lp[:,words]=F.logsigmoid(-logit)[:,None]+old_logp;lp[:,-1]=F.logsigmoid(logit)
        return dict(log_probs=lp,words=words,p_new=logit.sigmoid(),old_prob=weights,cos=cos)

    def runtime(self,unknown,memory):
        if not memory.features:
            h=unknown.new_empty(0,unknown.shape[-1]);ids=torch.empty(0,device=unknown.device,dtype=torch.long)
        else:
            h,_,ids,valid=memory.tensors();h=h[valid];ids=ids[valid]
        return self.associate(unknown,h,ids)

    def assign(self,output,used):
        lp=output['log_probs'];n=len(lp);slots=self.slots;words=output['words'];new=output['p_new']>self.threshold
        assigned=torch.full((n,),slots,device=lp.device,dtype=torch.long);conflicts=torch.zeros(n,device=lp.device,dtype=torch.bool)
        if len(words):
            probability,column=output['old_prob'].max(-1);proposal=words[column];score=(1-output['p_new'])*probability
            for word in proposal[~new].unique():
                candidates=((proposal==word)&(~new)).nonzero().flatten();winner=candidates[score[candidates].argmax()];assigned[winner]=word
                losers=candidates[candidates!=winner];conflicts[losers]=True
        free=[i for i in range(slots) if i not in used];born=(assigned==slots).nonzero().flatten()
        if len(born)>len(free):raise OverflowError('No global IDs recycled; streaming vocabulary exhausted')
        if len(born):assigned[born]=torch.tensor(free[:len(born)],device=lp.device)
        return assigned,dict(gate_new=int(new.sum()) if len(words) else n,conflict_new=int(conflicts.sum()),history_objects=len(words),assigned_new=len(born))

```

## ome.py

[原文件](training/source/streamid/ome.py)

```python
"""Gaussian-aware, Thing-ID-routed bidirectional updates; ALL tokens retained.

All attention reads the same pre-update pair. Routing/selection is discrete and
never propagates RGB gradients into object/identity heads. No state is stored in
this module: callers own the records, avoiding train/eval or scene leakage.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .gaussian_geometry import GaussianGroupEncoder,gs_metadata,scene_frame,refresh_metadata
from .vendor.s2tok.rope3d import Rope3D


class ObjectMemoryExpansion(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261204)
            d=c.reconstruction_dim;h=c.ome_dim
            self.norm=nn.LayerNorm(d)
            self.query=nn.Linear(d,h);self.key=nn.Linear(d,h);self.value=nn.Linear(d,h)
            self.color_norm=nn.LayerNorm(d);self.color_value=nn.Linear(d,h)
            self.position=nn.Sequential(nn.Linear(3,h),nn.GELU(),nn.Linear(h,h))
            self.token_out=nn.Linear(h,d);self.color_out=nn.Linear(h,d)
            # Small bounded residuals, with nonzero attention gradients at step1.
            self.token_gate=nn.Parameter(torch.tensor(.1));self.color_gate=nn.Parameter(torch.tensor(.1))
        if c.ome_mode!='update':raise ValueError('GS-aware experiment supports update only; no error head/selection')
        # Preserve the control RNG clock/common head initialization, then
        # remove the additive position module entirely from the actual model.
        del self.position
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261206)
            self.group_encoder=GaussianGroupEncoder(c.ome_group_dim)
            self.group_query=nn.Linear(c.ome_group_dim,h)
            self.group_key=nn.Linear(c.ome_group_dim,h)
        if h<6*c.ome_rope_pairs_per_axis:raise ValueError('3D RoPE does not fit attention dimension')
        self.rope=Rope3D(c.ome_rope_pairs_per_axis)

    def routes(self,channels):
        # A2 independent sigmoid layout has slots+2 Stuff channels, NO void.
        # Choose the dominant accepted channel; Stuff and all-zero tokens do
        # not enter Thing-ID attention. Never renormalize across query/ID slots.
        if channels.shape[-1]!=self.c.id_slots+2:raise ValueError('A2 OME expects independent ID+2Stuff channels')
        mass,index=channels.detach().max(-1)
        return index.masked_fill((mass<=0)|(index>=self.c.id_slots),-1)

    def _pair(self,current,history,current_color,history_color,cpos,hpos,cweight,hweight,cattrs,hattrs,origin,radius):
        cn=self.norm(current);hn=self.norm(history)
        cg=self.group_encoder(cattrs,cpos,radius);hg=self.group_encoder(hattrs,hpos,radius)
        cq=self.query(cn)+self.group_query(cg);hq=self.query(hn)+self.group_query(hg)
        ck=self.key(cn)+self.group_key(cg);hk=self.key(hn)+self.group_key(hg)
        # Both frames/directions use the SAME causal scene frame and wavelength
        # anchors; no per-query/per-frame normalization or raw-anchor positions.
        top=(2./self.c.ome_rope_rho_ref)*radius;bottom=24.*radius
        def rotate(value,pos):
            count=len(pos)
            return self.rope(value[None,None],(pos-origin)[None],top.expand(1,count),bottom.expand(1,count))[0,0]
        cq=rotate(cq,cpos);ck=rotate(ck,cpos);hq=rotate(hq,hpos);hk=rotate(hk,hpos)
        cv=self.value(cn);hv=self.value(hn)
        ccv=self.color_value(self.color_norm(current_color));hcv=self.color_value(self.color_norm(history_color))
        cm=F.scaled_dot_product_attention(cq[None,None],hk[None,None],torch.cat((hv,hcv),-1)[None,None],attn_mask=hweight.clamp_min(1e-6).log()[None,None,None])[0,0]
        hm=F.scaled_dot_product_attention(hq[None,None],ck[None,None],torch.cat((cv,ccv),-1)[None,None],attn_mask=cweight.clamp_min(1e-6).log()[None,None,None])[0,0]
        cm,ccm=cm.chunk(2,-1);hm,hcm=hm.chunk(2,-1)
        return cm,hm,ccm,hcm

    def append(self,records,current,reconstruction):
        """Simultaneous pre-update attention; re-decode then refresh detached GS state."""
        zero=current['tokens'].sum()*0
        stats=dict(matched_tokens=0,updated_history_tokens=0,input_tokens=len(current['tokens']),retained_tokens=len(current['tokens']))
        if not records:return records+[current],zero,stats
        lengths=[len(r['tokens']) for r in records]
        old={k:torch.cat([r[k] for r in records],0) for k in current}
        cr=self.routes(current['channels']);hr=self.routes(old['channels'])
        ct=current['tokens'];cc=current['color_tokens'];ht=old['tokens'];hc=old['color_tokens']
        current_updated=torch.zeros(len(ct),dtype=torch.bool,device=ct.device)
        history_updated=torch.zeros(len(ht),dtype=torch.bool,device=ht.device)
        origin,radius=scene_frame(torch.cat((current['gs_center'],old['gs_center'])),torch.cat((current['gs_mass'],old['gs_mass'])),self.c.ome_radius_floor)
        for word in torch.unique(cr[cr>=0]).tolist():
            ci=(cr==word).nonzero().flatten();hi=(hr==word).nonzero().flatten()
            if not len(hi):continue  # new IDs always expand directly
            cw=current['channels'][ci,word].detach().float();hw=old['channels'][hi,word].detach().float()
            args=(current['tokens'][ci],old['tokens'][hi],current['color_tokens'][ci],old['color_tokens'][hi],current['gs_center'][ci],old['gs_center'][hi],cw,hw,current['gs_attributes'][ci],old['gs_attributes'][hi],origin,radius)
            if self.c.checkpoint_blocks and self.training and torch.is_grad_enabled():cm,hm,ccm,hcm=checkpoint(self._pair,*args,use_reentrant=False)
            else:cm,hm,ccm,hcm=self._pair(*args)
            tg=.1*self.token_gate.tanh();cg=.1*self.color_gate.tanh()
            ct=ct.index_copy(0,ci,(current['tokens'][ci]+tg*cw[:,None]*self.token_out(cm)).to(ct.dtype))
            ht=ht.index_copy(0,hi,(old['tokens'][hi]+tg*hw[:,None]*self.token_out(hm)).to(ht.dtype))
            cc=cc.index_copy(0,ci,(current['color_tokens'][ci]+cg*cw[:,None]*self.color_out(ccm)).to(cc.dtype))
            hc=hc.index_copy(0,hi,(old['color_tokens'][hi]+cg*hw[:,None]*self.color_out(hcm)).to(hc.dtype))
            stats['matched_tokens']+=len(ci);stats['updated_history_tokens']+=len(hi)
            current_updated[ci]=True;history_updated[hi]=True
        old=dict(old,tokens=ht,color_tokens=hc)
        updated=[];start=0
        for length in lengths:
            updated.append({k:v[start:start+length] for k,v in old.items()});start+=length
        current=dict(current,tokens=ct,color_tokens=cc)
        updated.append(current)
        masks=list(history_updated.split(lengths))+[current_updated]
        updated=refresh_metadata(reconstruction,updated,masks,self.c.children,self.c.ome_median_iterations)
        return updated,zero,stats


def record_from_frame(result,t,channels,children,median_iterations=8):
    n=result['tokens'].shape[2]
    if channels.shape[0]!=n*children:raise ValueError('Gaussian channels and parent token order disagree')
    parent=channels.reshape(n,children,-1)
    if not torch.allclose(parent,parent[:,:1].expand_as(parent),atol=1e-6):raise ValueError('OME requires inherited parent membership')
    return dict(tokens=result['tokens'][0,t],color_tokens=result['color_tokens'][0,t],
        anchors=result['anchors'][0,t],radii=result['anchor_radii'][0,t],channels=parent[:,0],
        **gs_metadata(result['gaussians'][0,t],children,median_iterations))


def decode_records(reconstruction,records,children):
    tokens=torch.cat([r['tokens'] for r in records],0)[None]
    colors=torch.cat([r['color_tokens'] for r in records],0)[None]
    anchors=torch.cat([r['anchors'] for r in records],0)[None]
    radii=torch.cat([r['radii'] for r in records],0)[None]
    channels=torch.cat([r['channels'] for r in records],0).repeat_interleave(children,0)[None]
    gs=reconstruction.decode_tokens(tokens,colors,anchors,radii)
    return dict(gaussians=gs,channels=channels,num_tokens=tokens.shape[1])

```
