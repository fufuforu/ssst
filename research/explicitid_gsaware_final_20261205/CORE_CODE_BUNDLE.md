# 核心代码合集

以下内容逐字摘自本次训练代码快照；完整文件、依赖、运行入口和状态说明以README为准。

## config.py

原始文件：[查看](training/source/streamid/config.py)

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
    object_query_init: str = 'sam_geometry_superpoint_pool'
    object_superpoint_dim: int = 256
    geometry_source: str = 'depth_unprojected'
    isolate_understanding: bool = True
    tokens_per_frame: int = 1024
    anchor_sampling: str = 'fps'
    children: int = 16
    object_queries: int = 100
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

## model.py

原始文件：[查看](training/source/streamid/model.py)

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
        # Freeze each emitted frame; no old tokens/GS get decoded or updated again.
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
        earlier Context from final updated records would leak future updates.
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

## explicit_identity.py

原始文件：[查看](training/source/streamid/explicit_identity.py)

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

原始文件：[查看](training/source/streamid/explicit_runtime.py)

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

## losses.py

原始文件：[查看](training/source/streamid/losses.py)

```python
"""A2 source-supported many-to-one loss and per-positive-query MOTIP loss."""
import torch
from torch.nn import functional as F
from .rendering import global_channels


def gt_objects(semantic,instance):
    valid=(semantic>=0)&(semantic<20)&((semantic<2)|(instance>0))
    masks=[(semantic==cls)&valid for cls in (0,1)];classes=[0,1];ids=[0,0]
    for iid in torch.unique(instance[valid&(semantic>=2)&(instance>0)]).tolist():
        mask=(instance==iid)&valid&(semantic>=2);labels=semantic[mask].unique()
        if len(labels)!=1:raise ValueError('Inconsistent GT instance class')
        masks.append(mask);classes.append(int(labels[0]));ids.append(iid)
    return dict(masks=torch.stack(masks).float(),classes=torch.tensor(classes,device=semantic.device),
        ids=torch.tensor(ids,device=semantic.device),valid=valid)


def frame_loss(class_logits,masks,semantic,instance,c,query_valid=None,support=None):
    # BCE must run outside CUDA autocast, including the separate Stuff term.
    with torch.autocast(class_logits.device.type,enabled=False):
        return _frame_loss(class_logits.float(),masks.float(),semantic,instance,c,query_valid,support)


def _frame_loss(class_logits,masks,semantic,instance,c,query_valid=None,support=None):
    if support is None:raise ValueError('A2 many-to-one requires true SAM source support, no Hungarian fallback')
    gt=gt_objects(semantic,instance);q=len(class_logits);device=class_logits.device
    if masks.shape[0]!=q:raise ValueError('Independent Q mask channels required')
    if query_valid is None:query_valid=torch.ones(q,device=device,dtype=torch.bool)
    ns=support['num_superpoints'];stuff=support['stuff_indices']
    thing_query=query_valid.clone();thing_query[list(stuff)]=False
    with torch.no_grad():
        source=support['source_indices'];sp=support['source_superpoint_ids']
        sem=semantic.flatten()[source];inst=instance.flatten()[source]
        valid=(sem>=0)&(sem<20)&((sem<2)|(inst>0))
        counts=torch.bincount(sp[valid],minlength=ns).clamp_min(1)
        scores=masks.new_zeros(ns,len(gt['ids'])-2)
        for col,iid in enumerate(gt['ids'][2:]):
            hit=valid&(sem>=2)&(inst==iid)
            scores[:,col]=torch.bincount(sp[hit],minlength=ns).float()/counts
        allowed=(scores>0)&(scores>=c.support_purity)
        qi=allowed.any(1).nonzero().flatten()
        ki=scores.masked_fill(~allowed,-1)[qi].argmax(1)+2 if len(qi) else qi
    labels=torch.full((q,),20,device=device,dtype=torch.long);labels[qi]=gt['classes'][ki]
    labels[stuff[0]]=0;labels[stuff[1]]=1
    ids=torch.zeros(q,device=device,dtype=torch.long);ids[qi]=gt['ids'][ki]
    # Unmatched fallback queries are genuine no-object negatives; no fabricated
    # source assignment. Fixed Stuff seeds are supervised separately, like A2.
    negative=thing_query.clone();negative[qi]=False
    zero=masks.sum()*0+class_logits.sum()*0
    def instance_mean(x):
        unique,inverse=torch.unique(ki,sorted=True,return_inverse=True)
        sums=x.new_zeros(len(unique)).index_add(0,inverse,x)
        return (sums/torch.bincount(inverse,minlength=len(unique)).to(x.dtype)).mean()
    classification=tb=td=sb=sd=zero
    if bool(gt['valid'].any()):
        # Exactly A2's 19-way Thing/noobj CE, positive GT-group mean and
        # negative-query mean computed independently.
        per=F.cross_entropy(class_logits[:,2:].float(),(labels-2).clamp_min(0),reduction='none')
        groups=len(ki.unique());denom=groups+(.1 if bool(negative.any()) else 0.)
        positive=instance_mean(per[qi])*groups if len(qi) else zero
        background=.1*per[negative].mean() if bool(negative.any()) else zero
        classification=(positive+background)/max(denom,1e-6)
        flat=masks.flatten(1)[:,gt['valid'].flatten()].float().clamp(1e-6,1-1e-6)
        targets=gt['masks'].flatten(1)[:,gt['valid'].flatten()]
        if len(qi):
            p,y=flat[qi],targets[ki]
            tb=instance_mean(F.binary_cross_entropy(p,y,reduction='none').mean(-1))
            td=instance_mean(1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1))
        p,y=flat[list(stuff)],targets[:2]
        sb=F.binary_cross_entropy(p,y)
        sd=(1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1)).mean()
    rows=torch.cat((qi,torch.tensor(stuff,device=device)));cols=torch.cat((ki,torch.arange(2,device=device)))
    return dict(classification=classification,mask_bce=tb+sb,mask_dice=td+sd,
        thing_bce=tb,thing_dice=td,stuff_bce=sb,stuff_dice=sd,
        matched_ids=ids,thing_valid=ids>0,labels=labels,rows=rows,cols=cols,gt=gt,
        positive_queries=qi,positive_gt_columns=ki,unsupported_GT_count=int((~allowed.any(0)).sum()),thing_query=thing_query)


def understanding_loss(model,result,supervision,renderer,generator=None):
    c=model.c;rows=[];renders=[]
    for t in range(result['tokens'].shape[1]):
        render=renderer(result['gaussians'][:,t],result['gaussian_membership'][:,t],
            supervision['c2w'][t:t+1][None],supervision['k'][t:t+1][None],detach_geometry_for_masks=c.isolate_understanding)
        renders.append(render)
        rows.append(frame_loss(result['class_logits'][0,t],render['masks'][0,0],supervision['semantic'][t],
            supervision['instance'][t],c,result['query_valid'][0,t],result['query_support'][t]))
    matched=torch.stack([r['matched_ids'] for r in rows]);valid=torch.stack([r['thing_valid'] for r in rows])
    identity=model.identity.training_clip(result['object_tokens'][0],matched,valid,generator)
    terms={name:torch.stack([r[name] for r in rows]).mean() for name in ['classification','mask_bce','mask_dice','thing_bce','thing_dice','stuff_bce','stuff_dice']}
    terms['id_prediction']=identity['loss']
    terms['total']=c.lambda_cls*terms['classification']+c.lambda_mask*(c.mask_bce_weight*terms['mask_bce']+c.mask_dice_weight*terms['mask_dice'])+c.lambda_id*terms['id_prediction']
    return terms,dict(matches=rows,id=identity,renders=renders)


def teacher_forced_scene(result,diagnostic,slots,upto=None):
    if upto is None:upto=len(diagnostic['matches'])
    features=[]
    for t,row in enumerate(diagnostic['matches'][:upto]):
        selected=torch.zeros_like(row['labels'],dtype=torch.bool);selected[row['rows']]=True
        features.append(global_channels(result['gaussian_membership'][0,t],row['labels'],diagnostic['id']['memory_ids'][t],slots,selected))
    return result['gaussians'][:,:upto].flatten(1,2),torch.cat(features,0)[None]

```

## ome.py

原始文件：[查看](training/source/streamid/ome.py)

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

## gaussian_geometry.py

原始文件：[查看](training/source/streamid/gaussian_geometry.py)

```python
"""Detached Gaussian geometry for memory attention; original anchors are immutable.

GS layout follows Reconstruction.decode_tokens: XYZ0:3, opacity3, scale4:7,
unit quaternion(wxyz)7:11, SH1 coefficients11:23. No head parameter is copied
or changed here. S2Tok's Weiszfeld and scene-radius/RoPE equations are reused;
world coordinates are NOT clamped to [-10,10] (preserve the actual scene gauge).
"""
import torch
from torch import nn
from torch.nn import functional as F
from .vendor.s2tok.rope3d import weighted_weiszfeld,cloud_center_and_radius


@torch.no_grad()
def gs_metadata(gaussians,children=16,iterations=8):
    if gaussians.ndim!=2 or gaussians.shape[-1]!=23 or gaussians.shape[0]%children:
        raise ValueError('Expected contiguous parent-grouped SH1 Gaussians [N*children,23]')
    with torch.autocast(gaussians.device.type,enabled=False):
        groups=gaussians.detach().float().reshape(-1,children,23)[...,:11].contiguous()
        if not torch.isfinite(groups).all():raise FloatingPointError('Nonfinite GS geometry in memory')
        opacity=groups[...,3]
        if (opacity<0).any() or (opacity>1).any() or (groups[...,4:7]<0).any():
            raise ValueError('Expected activated opacity/scale, not raw head logits')
        mass=opacity.sum(-1)
        weights=torch.where(mass[:,None]>1e-3,opacity,torch.ones_like(opacity))
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
        center=weighted_weiszfeld(groups[...,:3],weights,iterations)
        return dict(gs_attributes=groups,gs_center=center,gs_mass=mass)


@torch.no_grad()
def scene_frame(centers,mass,radius_floor=1e-4):
    """One common frame for ALL current/history Q/K in the causal append.

    Closest75% mass-weighted radius and geometric-median origin follow S2Tok.
    Uniform fallback covers transparent clouds; radius floor covers coincident
    groups. No future frame or ground truth contributes to this frame.
    """
    with torch.autocast(centers.device.type,enabled=False):
        x=centers.detach().float();w=mass.detach().float()
        if x.ndim!=2 or x.shape[-1]!=3 or w.shape!=(len(x),):raise ValueError('Scene geometry shape')
        if not len(x) or not torch.isfinite(x).all() or not torch.isfinite(w).all():raise ValueError('Invalid scene geometry')
        if float(w.sum())<=1e-8:w=torch.ones_like(w)
        w=w/w.sum().clamp_min(1e-12)
        origin,radius=cloud_center_and_radius(x,w)
        return origin,radius.clamp_min(radius_floor)


def quaternion_matrix(q):
    """wxyz -> rotation matrix; invariant to quaternion sign."""
    q=F.normalize(q,dim=-1,eps=1e-8)
    identity=torch.zeros_like(q);identity[...,0]=1
    q=torch.where(q.norm(dim=-1,keepdim=True)>1e-6,q,identity)
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)


@torch.no_grad()
def group_inputs(attributes,centers,radius):
    """13D/GS: relativeXYZ3, logScale3, trace-normalized covariance6, alpha1.

    Inputs detach here, but the shared MLP/pooling in GroupEncoder is trainable.
    Covariance avoids quaternion sign and isotropic-rotation ambiguity. Common
    scene-radius units make XYZ/log-scale comparable across the two directions.
    """
    with torch.autocast(attributes.device.type,enabled=False):
        a=attributes.detach().float();c=centers.detach().float();r=radius.detach().float().clamp_min(1e-8)
        xyz=(a[...,:3]-c[:,None])/r
        scales=a[...,4:7].clamp_min(1e-8)
        log_scale=(scales/r).clamp_min(1e-8).log()
        rotation=quaternion_matrix(a[...,7:11])
        covariance=(rotation*scales.square()[...,None,:])@rotation.transpose(-1,-2)
        covariance=covariance/covariance.diagonal(dim1=-2,dim2=-1).sum(-1)[...,None,None].clamp_min(1e-16)
        descriptor=torch.stack((covariance[...,0,0],covariance[...,1,1],covariance[...,2,2],
            covariance[...,0,1],covariance[...,0,2],covariance[...,1,2]),-1)
        return torch.cat((xyz,log_scale,descriptor,a[...,3:4]),-1)


class GaussianGroupEncoder(nn.Module):
    def __init__(self,dim=256):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(13,128),nn.GELU(),nn.Linear(128,dim),nn.GELU())
        self.norm=nn.LayerNorm(dim)

    def forward(self,attributes,centers,radius):
        inputs=group_inputs(attributes,centers,radius)
        feature=self.mlp(inputs)
        opacity=attributes.detach()[...,3].float();mass=opacity.sum(-1,keepdim=True)
        weights=torch.where(mass>1e-3,opacity,torch.ones_like(opacity))
        weights=(weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)).to(feature.dtype)
        return self.norm((feature*weights[...,None]).sum(-2))


@torch.no_grad()
def refresh_metadata(reconstruction,records,masks,children,iterations=8):
    """Re-decode changed spatial/color tokens only, AFTER both directions.

    Old input records are never mutated. Unobserved/new-object metadata remains
    byte-identical. This decode is detached and does not replace the final
    differentiable scene decode used for RGB learning.
    """
    indices=[m.nonzero().flatten() for m in masks]
    if not any(len(ix) for ix in indices):return records
    tokens=torch.cat([r['tokens'][ix] for r,ix in zip(records,indices)],0)[None]
    colors=torch.cat([r['color_tokens'][ix] for r,ix in zip(records,indices)],0)[None]
    anchors=torch.cat([r['anchors'][ix] for r,ix in zip(records,indices)],0)[None]
    radii=torch.cat([r['radii'][ix] for r,ix in zip(records,indices)],0)[None]
    gs=reconstruction.decode_tokens(tokens,colors,anchors,radii)[0]
    metadata=gs_metadata(gs,children,iterations);result=[];start=0
    for record,ix in zip(records,indices):
        out=dict(record);end=start+len(ix)
        for key,value in metadata.items():out[key]=record[key].index_copy(0,ix,value[start:end])
        result.append(out);start=end
    return result

```

## rendering.py

原始文件：[查看](training/source/streamid/rendering.py)

```python
"""Independent sigmoid channels, A2 alpha conditioning and panoptic assembly.

There is no normalized query distribution and no VOID feature channel. Void is
computed only by assembly: no eligible candidate with membership>=.5, alpha>.05,
or a candidate removed by the A2 competition-area test.
"""
from types import SimpleNamespace
import torch


def alpha_normalize_membership(mass,alpha):
    return torch.where(alpha>0,mass/alpha.clamp_min(1e-6),torch.zeros_like(mass)).clamp(0,1)


class Renderer:
    def __init__(self,size=256,near=.01,far=100.):
        from .vendor.local_renderer.sh1 import SH1Renderer
        self.native=SH1Renderer(SimpleNamespace(img_size=(size,size),znear=near,zfar=far,deferred_bp=False))
    def __call__(self,gs,features,c2w,k,detach_geometry_for_masks=False):
        view=torch.linalg.inv(c2w).transpose(-1,-2)
        intr=torch.stack((k[...,0,0],k[...,1,1],k[...,0,2],k[...,1,2]),-1)
        with torch.autocast(gs.device.type,enabled=False):
            rgb=self.native.render(gs.float(),view.float(),gs.new_zeros(3),intr.float())
            mg,mv,mk=(gs.detach(),view.detach(),intr.detach()) if detach_geometry_for_masks else (gs,view,intr)
            masks=self.native.render_feature_channels(mg.float(),features.float(),mv.float(),mk.float())
        return dict(rgb=rgb['images_pred'],depth=rgb['depths_pred'],alpha=masks['alphas_pred'],
            masks=alpha_normalize_membership(masks['images_pred'],masks['alphas_pred']))


def global_channels(membership,classes,ids,slots,valid=None):
    """Per-GS maximum over duplicate positive queries, not probability summation.

    Across time, GS are concatenated and rasterized ONCE, then divided by the
    joint scene alpha ONCE. Already-normalized per-frame masks are never summed.
    """
    if membership.shape[-1]!=len(classes):raise ValueError('Sigmoid channels must have Q columns, no void')
    channels=[]
    if valid is None:valid=torch.ones_like(classes,dtype=torch.bool)
    for word in range(slots+2):
        if word<slots:keep=valid&(classes>=2)&(classes<20)&(ids==word)
        else:keep=valid&(classes==word-slots)
        channels.append(membership[:,keep].amax(-1) if bool(keep.any()) else membership.sum(-1)*0)
    return torch.stack(channels,-1)


@torch.no_grad()
def context_mask_nms(p,regions,alpha,thing_valid,iou_threshold=.7):
    """A2 class-aware NMS, adapted from joint Context2 to the CURRENT frame only."""
    prob,cls=p[:,2:20].max(-1)
    eligible=thing_valid&(p.argmax(-1)!=20)&(prob>=.05)
    masks=(regions>=.5)&(alpha>.05)
    flat=masks.flatten(1);area=flat.sum(1);eligible &= area>0
    scores=prob*(regions.flatten(1)*flat).sum(1)/area.clamp_min(1)
    keep=torch.zeros_like(eligible);selected=[]
    for q in torch.argsort(scores,descending=True,stable=True).tolist():
        if not bool(eligible[q]):continue
        peers=[j for j in selected if int(cls[j])==int(cls[q])]
        if peers:
            inter=(flat[peers]&flat[q]).sum(1)
            iou=inter/(area[peers]+area[q]-inter).clamp_min(1)
            if bool((iou>iou_threshold).any()):continue
        keep[q]=True;selected.append(q)
    return keep,scores


@torch.no_grad()
def assemble(regions,alpha,p,thing_valid,stuff_indices,eligible):
    """Exact A2 candidate/score/competition-area/void rules, generalized slots.

    p uses internal20classes + noobj; regions[V,Q,H,W]. Stuff order may lie
    between source queries and fallback queries. Output IDs are q+1 for Things.
    """
    v,q,h,w=regions.shape;sem=torch.full((v,h,w),255,device=regions.device,dtype=torch.long)
    ins=torch.zeros_like(sem);kept=torch.zeros(q,device=regions.device,dtype=torch.bool)
    cls=p[:,2:20].argmax(-1)+2;prob=p[:,2:20].max(-1).values
    for j in range(v):
        candidates=(regions[j]>=.5)&(alpha[j,0]>.05)&eligible[:,None,None]
        scores=regions[j]*prob[:,None,None]
        for c,index in enumerate(stuff_indices):
            candidates[index]=(regions[j,index]>=.5)&(alpha[j,0]>.05)
            scores[index]=regions[j,index]
        maximum,winner=scores.masked_fill(~candidates,-1).max(0);has=maximum>=0
        raw=candidates.flatten(1).sum(-1)
        for k in thing_valid.nonzero().flatten().tolist():
            if not bool(eligible[k]) or not int(raw[k]):continue
            won=(winner==k)&has
            if float(won.sum())/int(raw[k])<.5:has &= winner!=k
        for k in thing_valid.nonzero().flatten().tolist():
            take=has&(winner==k)
            if bool(take.any()):kept[k]=True
            sem[j][take]=cls[k];ins[j][take]=k+1
        for c,index in enumerate(stuff_indices):
            take=has&(winner==index);sem[j][take]=c
    return dict(semantic=sem,instance=ins,kept=kept)


@torch.no_grad()
def panoptic(masks,memory,slots,threshold=.5,alpha=None):
    if masks.shape[1]!=slots+2 or alpha is None:raise ValueError('Independent channels require explicit joint alpha')
    p=masks.new_zeros(slots+2,21);eligible=torch.zeros(slots+2,device=masks.device,dtype=torch.bool)
    for word in sorted(memory.used):
        p[word,:20]=memory.probabilities(word);p[word,20]=(1-p[word,:20].sum()).clamp_min(0)
        eligible[word]=(p[word].argmax()!=20)&(p[word,2:20].max()>=.05)
    p[slots,0]=p[slots+1,1]=1
    things=torch.arange(slots+2,device=masks.device)<slots
    out=assemble(masks,alpha,p,things,(slots,slots+1),eligible)
    semantic=torch.einsum('vqhw,qc->vchw',masks,p[:,:20])
    semantic/=semantic.sum(1,keepdim=True).clamp_min(1e-6)
    packed=torch.where(out['semantic']<20,(out['semantic']+1)*1000+out['instance'],torch.zeros_like(out['instance']))
    return dict(semantic=out['semantic'],instance=out['instance'],panoptic=packed,semantic_scores=semantic)

```

## training.py

原始文件：[查看](training/source/streamid/training.py)

```python
import math,time
import torch
from torch.nn import functional as F
from .cameras import render_camera_gauge
from .losses import understanding_loss,teacher_forced_scene
from .logging import identity_accuracy
from .rendering import context_mask_nms,assemble


from .recipe import ssim_loss,schedule,geometry_terms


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
        # Strict prefixes: frame0 never reads GS1, frame1 reads GS0+GS1.
        contexts=[];global_context_terms=[]
        for t in range(n):
            prefix_gs,prefix_channels=scenes[t]['gaussians'],scenes[t]['channels']
            rendered=model.renderer(prefix_gs,prefix_channels,geometry['c2w'][:,t:t+1],k[:,t:t+1],**mask_options)
            contexts.append(rendered)
            if t>0:  # first frame global mask equals its local scene; do not duplicate
                seen={int(i) for row in diagnostic['matches'][:t+1] for i in row['matched_ids'].tolist() if i>0}
                prefix_map={raw:word for raw,word in diagnostic['id']['mapping'].items() if raw in seen}
                global_context_terms.append(global_mask_loss(rendered['masks'][0],truth['semantic'][t:t+1],truth['instance'][t:t+1],prefix_map,c.id_slots))
        context={key:torch.cat([r[key] for r in contexts],1) for key in contexts[0]}
        gb=torch.stack([x[0] for x in global_context_terms]).mean() if global_context_terms else channels.sum()*0
        gd=torch.stack([x[1] for x in global_context_terms]).mean() if global_context_terms else channels.sum()*0
        rgb=torch.cat((context['rgb'],novel['rgb']),1).clamp(0,1)
        target=truth['rgb'][None]
        l1=(rgb-target).abs().mean();ssim=ssim_loss(rgb.flatten(0,1),target.flatten(0,1))
        with torch.autocast(images.device.type,enabled=False):
            lp=perceptual(rgb.flatten(0,1).float()*2-1,target.flatten(0,1).float()*2-1).mean() if perceptual is not None and weights['lpips'] else l1*0
        opacity=F.relu(math.log(.1)-gs[...,3].clamp_min(1e-8).log()).mean()
        chamfer,visibility=geometry_terms(gs,geometry,weights['chamfer']>0)
        reconstruction=l1+c.ssim_weight*ssim+weights['lpips']*lp+weights['opacity']*opacity+weights['chamfer']*chamfer+visibility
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
        per_view=-10*(rgb-target).square().flatten(2).mean(-1).clamp_min(1e-12).log10()
        row={'loss/depth_distillation':float(distill_depth),'loss/camera_distillation':float(distill_camera),'geometry/fov_min':float(geometry['camera'][...,7:].min()),'geometry/fov_max':float(geometry['camera'][...,7:].max()),'geometry/focal_min':float(geometry['intrinsics'][...,:2,:2].diagonal(dim1=-2,dim2=-1).min()),'geometry/depth_median':float(geometry['depth'].median()),'recipe/geometry_lr':weights['lr']*.1,'recipe/lr':weights['lr'],'recipe/lpips_weight':weights['lpips'],'recipe/chamfer_weight':weights['chamfer'],'loss/chamfer':float(chamfer),'loss/visibility':float(visibility),'loss/total':float(total),'loss/reconstruction':float(reconstruction),
            **{'loss/'+key:float(value) for key,value in losses.items() if key!='total'},
            'loss/causal_global_mask_bce_teacher_forced':float(gb),'loss/causal_global_mask_dice_teacher_forced':float(gd),'loss/novel_mask_bce_teacher_forced':float(nb),'loss/novel_mask_dice_teacher_forced':float(nd),
            'rec/context_psnr':float(per_view[:,:n].mean()),'rec/novel_psnr':float(per_view[:,n:].mean()),
            'memory/num_reconstruction_tokens':n*c.tokens_per_frame,'memory/num_gaussians':gs.shape[1],
            'memory/num_historical_object_tokens':sum(int(row['thing_valid'].sum()) for row in diagnostic['matches']),
            'memory/kv_cache_size':model.backbone.cache_bytes(),
            'runtime/peak_gpu_memory':torch.cuda.max_memory_allocated(images.device) if images.is_cuda else 0,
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
    return row,dict(result=result,diagnostic=diagnostic,novel=novel,context=context,gauge=gauge)

```

## evaluation/selected_metrics.py

```python
"""User-selected v4 metric definitions, model-independent predicted identity IDs."""
import numpy as np


def scope_metrics(pred_sem,pred_ids,gt_sem,gt_ids):
    ps,pi,gs,gi=[np.asarray(x,dtype=np.int64) for x in [pred_sem,pred_ids,gt_sem,gt_ids]]
    if not (ps.shape==pi.shape==gs.shape==gi.shape) or ps.ndim!=3:raise ValueError('Expected matching [V,H,W] maps')
    if ps.min()<0 or ps.max()>20 or gs.min()<0 or gs.max()>20:raise ValueError('Use common semantic0=void,1..20=ScanNet')
    if pi.min()<0 or gi.min()<0:raise ValueError('Negative instance ID')
    frames=[]
    for p,g in zip(ps,gs):
        conf=np.bincount((g*21+p).ravel(),minlength=441).reshape(21,21)
        inter=conf.diagonal();union=conf.sum(0)+conf.sum(1)-inter
        cls=np.flatnonzero(union[3:]>0)+3
        frames.append(dict(intersections=inter[1:].tolist(),unions=union[1:].tolist(),
            mIoU18=float(np.mean(inter[cls]/union[cls])) if len(cls) else None))
    gtvalues=np.unique(gi[(gs>=3)&(gs<=20)&(gi>0)])
    # Native StreamID predictions already set Stuff IDs to0. This explicit
    # candidate filter also permits exact replay of SIU3R's fused Stuff IDs.
    predvalues=np.unique(pi[(ps>=3)&(ps<=20)&(pi>0)])
    ng=len(gtvalues);nq=len(predvalues);views=len(ps)
    pa=np.zeros((views,nq),dtype=np.int64);ga=np.zeros((views,ng),dtype=np.int64);intersection=np.zeros((views,ng,nq),dtype=np.int64)
    classes=[]
    for iid in gtvalues:
        labels=np.unique(gs[(gi==iid)&(gs>=3)&(gs<=20)])
        if len(labels)!=1:raise ValueError('GT ID changes semantic class')
        classes.append(int(labels[0]))
    query_classes=[]
    for iid in predvalues:
        labels,counts=np.unique(ps[pi==iid],return_counts=True);query_classes.append(int(labels[np.argmax(counts)]))
    for t in range(views):
        gm=np.zeros(gs[t].shape,dtype=np.int64);pm=np.zeros(ps[t].shape,dtype=np.int64)
        valid=(gs[t]>=3)&(gs[t]<=20)&(gi[t]>0);gm[valid]=np.searchsorted(gtvalues,gi[t][valid])+1
        # All pixels with selected ID enter its predicted mask, including GT void.
        valid=np.isin(pi[t],predvalues) & (pi[t]>0)
        if nq:pm[valid]=np.searchsorted(predvalues,pi[t][valid])+1
        cross=np.bincount((gm*(nq+1)+pm).ravel(),minlength=(ng+1)*(nq+1)).reshape(ng+1,nq+1)
        ga[t]=cross[1:].sum(1);pa[t]=cross[:,1:].sum(0);intersection[t]=cross[1:,1:]
    visible=ga>0;nv=visible.sum(0);union=ga[:,:,None]+pa[:,None,:]-intersection
    ious=np.divide(intersection,union,out=np.zeros_like(intersection,dtype=float),where=union>0)
    scores=(ious*visible[:,:,None]).sum(0)/np.maximum(nv[:,None],1)
    rows=[]
    for i,iid in enumerate(gtvalues):
        gated=scores[i]*(np.array(query_classes)==classes[i])
        j=int(np.argmax(gated)) if nq and gated.max()>0 else None
        k=int(np.argmax(scores[i])) if nq and scores[i].max()>0 else None
        rows.append(dict(gt_instance=int(iid),semantic=classes[i],visible_frames=np.flatnonzero(visible[:,i]).tolist(),
            T_mIoU=float(gated[j]) if j is not None else 0.,T_mIoU_predicted_id=int(predvalues[j]) if j is not None else None,
            T_SR=int((pa[visible[:,i],k]>0).all()) if k is not None else 0,T_SR_predicted_id=int(predvalues[k]) if k is not None else None))
    return dict(semantic_frames=frames,objects=rows,num_GT_objects=ng,num_predicted_identities=nq,
        T_mIoU_sum=sum(o['T_mIoU'] for o in rows),T_SR_sum=sum(o['T_SR'] for o in rows))


def aggregate(records):
    scopes={}
    for name in ['context2','novel4','all_target6']:
        rows=[r['scopes'][name] for r in records];frames=[f for r in rows for f in r['semantic_frames']]
        values=[f['mIoU18'] for f in frames if f['mIoU18'] is not None];objects=sum(r['num_GT_objects'] for r in rows)
        rgb=[f for r in rows for f in r['rgb_frames']]
        s={k:float(np.mean([f[k] for f in rgb])) for k in ['psnr','ssim','png_fixed1_psnr','png_fixed1_ssim','png_original_default_psnr','png_original_default_ssim']}
        s.update(mIoU=float(np.mean(values)) if values else None,T_mIoU=sum(r['T_mIoU_sum'] for r in rows)/objects if objects else None,
            T_SR=sum(r['T_SR_sum'] for r in rows)/objects if objects else None,objects=objects,frames=len(rgb),semantic_defined_frames=len(values),semantic_undefined_frames=len(frames)-len(values))
        scopes[name]=s
    return scopes

```
