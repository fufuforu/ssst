# 90244 + 90261：当前待跑实验核心实现全文

先读 [README.md](README.md)。以下为实际完整源码；两套实验尚未联合运行，也尚无正式结果。

## 90261：重建帮助理解

### source/streamid/history_understanding.py

[源码](../reconstruction_guided_understanding_frozen89557_20261208_v1/source/streamid/history_understanding.py)；SHA256：`686e7bf2d78e6181f471cdf5ec9542ba4bac5a4e69d866a17d0ea60d6ed281a6`。

```python
"""Previous scene guides current understanding; never receives GT or updated scene."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .gaussian_geometry import scene_frame


class HistoryUnderstanding(nn.Module):
    def __init__(self,c,variant):
        super().__init__();self.c=c;self.variant=variant;d=c.object_dim;h=256
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261208)
            self.query=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,h))
            self.token=nn.Sequential(nn.LayerNorm(c.reconstruction_dim),nn.Linear(c.reconstruction_dim,h))
            self.group=nn.Linear(c.ome_group_dim,h)
            self.position=nn.Sequential(nn.Linear(3,h),nn.GELU(),nn.Linear(h,h))
            self.value=nn.Linear(h,h);self.out=nn.Linear(h,d)
            nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
            if variant in ['U2','U3']:
                self.completion_gate=nn.Sequential(nn.Linear(2*h,64),nn.GELU(),nn.Linear(64,1))
                nn.init.zeros_(self.completion_gate[-1].weight);nn.init.zeros_(self.completion_gate[-1].bias)
            if variant=='U3':
                self.generate=nn.Sequential(nn.LayerNorm(2*h),nn.Linear(2*h,d),nn.GELU(),nn.LayerNorm(d))
        self.context=None;self.stats={}

    def set_context(self,records,current,geometry,ome,renderer,reconstruction):
        self.context=None;self.stats=dict(history_tokens=0,visible_history_objects=0,generated_queries=0)
        if not records:return
        # Scene records remain sole persistent history owner. All derived data expire this frame.
        with torch.no_grad():
            old={k:torch.cat([r[k] for r in records]) for k in records[0]}
            pos=old['gs_center'];mass=old['gs_mass'];origin,radius=scene_frame(pos,mass,self.c.ome_radius_floor)
            g=ome.group_encoder(old['gs_attributes'],pos,radius).detach()
        token=self.token(old['tokens'].detach().float())+self.group(g.float())+self.position(((pos-origin)/radius).detach().float())
        self.context=dict(old=old,token=token,origin=origin,radius=radius,geometry=geometry,current=current)
        self.stats['history_tokens']=len(pos)
        if self.variant not in ['U2','U3']:return
        from .ome import decode_records
        with torch.no_grad():
            k=geometry['intrinsics'].clone();k[...,:2,:]*=self.c.image_size/self.c.backbone_size
            scene=decode_records(reconstruction,records,self.c.children)
            rendered=renderer(scene['gaussians'],scene['channels'],geometry['c2w'],k)
            masks=rendered['masks'][0,0,:self.c.id_slots]
            alpha=rendered['alpha'][0,0,0]
            depth=F.interpolate(geometry['depth'][0,0].permute(2,0,1)[None].float(),size=alpha.shape,mode='bilinear',align_corners=False)[0,0]
            predicted=rendered['depth'][0,0,0]
            rgb=F.interpolate(geometry['input_rgb'][0,0][None].float(),size=alpha.shape,mode='bilinear',align_corners=False)[0]
            color_error=(rendered['rgb'][0,0]-rgb).abs().mean(0)
            confidence=F.interpolate(geometry['confidence'][0,0][None,None].float(),size=alpha.shape,mode='bilinear',align_corners=False)[0,0]
            conf=confidence/(confidence+confidence.median().clamp_min(1e-6))
            valid=(depth>0)&(predicted>0)&torch.isfinite(depth)&torch.isfinite(predicted)
            mismatch=(predicted.clamp_min(1e-5).log()-depth.clamp_min(1e-5).log()).abs()
            # Soft support; no hard negative label from a disagreeing prediction.
            reliability=alpha.clamp(0,1)*torch.exp(-mismatch/.3)*torch.exp(-color_error/.3)*conf
            reliability=torch.where(valid,reliability,torch.zeros_like(reliability))
            soft=masks*reliability[None]
            area=(soft>.05).flatten(1).sum(-1)
            visible=(area>=16).nonzero().flatten()
            self.context.update(masks=masks,soft=soft,reliability=reliability,visible=visible)
            self.stats['visible_history_objects']=len(visible)

    def refine(self,q,centers):
        if self.context is None:return q
        x=self.context;tokens=x['token'];query=self.query(q.float())
        distance=torch.cdist(centers.detach().float(),x['old']['gs_center'].float())/x['radius']
        scores=query@tokens.T/math.sqrt(tokens.shape[-1])-distance.clamp(max=4)
        update=self.out(scores.softmax(-1)@self.value(tokens))
        return q+update.to(q.dtype)

    def complete(self,q,logits,anchor_source):
        if self.context is None or self.variant not in ['U2','U3']:return logits
        x=self.context;words=x['visible']
        if not len(words):return logits
        source=anchor_source.detach().long()
        prior=x['soft'][words].flatten(1)[:,source].T.float()
        weights=x['old']['channels'][:,words].detach().float()
        pooled=(weights.T@x['token'])/weights.sum(0)[:,None].clamp_min(1e-6)
        query=self.query(q.float())
        similarity=query@pooled.T/math.sqrt(query.shape[-1])
        # Current predicted membership determines which historical region can help.
        overlap=(logits.detach().float().sigmoid().T@prior)/logits.detach().float().sigmoid().sum(0)[:,None].clamp_min(1e-6)
        attention=(similarity+overlap.clamp_min(1e-6).log()).softmax(-1)
        matched=attention@pooled;target=prior@attention.T
        gate=2*torch.tanh(self.completion_gate(torch.cat((query,matched),-1))).T
        support=(prior.amax(-1)>0).float()[:,None]
        return logits+(gate*(target-logits.detach().float().sigmoid())*support).to(logits.dtype)

    def generate_queries(self,q,pos,support,anchor_source,memory,cloud):
        if self.context is None or self.variant!='U3':return q,pos,support
        x=self.context;visible=x['visible']
        if not len(visible):return q,pos,support
        # Support is drawn ONLY from current observed points, not historical ID labels.
        pixels=support['source_indices'].long();sp=support['source_superpoint_ids'];ns=support['num_superpoints']
        masks=x['soft'].flatten(1);chosen=[];sources=[]
        for word in visible.tolist():
            score=masks[word,pixels];ix=(score>.05).nonzero().flatten()
            if len(ix)<8:continue
            # Avoid reproducing a largely identical observed query. Fragmented coverage may still generate.
            hist=score>.05;best=0.
            for j in range(ns):
                observed=sp==j;inter=(hist&observed).sum();union=(hist|observed).sum().clamp_min(1)
                best=max(best,float(inter/union))
            if best>.7:continue
            ix=ix[score[ix].argsort(descending=True,stable=True)[:256]]
            chosen.append(word);sources.append(pixels[ix])
            if len(chosen)==16:break
        if not chosen:return q,pos,support
        words=torch.tensor(chosen,device=q.device);w=x['old']['channels'][:,words].detach().float()
        pooled=(w.T@x['token'])/w.sum(0)[:,None].clamp_min(1e-6)
        # Sample current patch memory under each historical soft mask.
        grid=memory.transpose(1,2).reshape(1,self.c.object_dim,*x['geometry']['grid'])
        observed=[]
        for pix in sources:
            xy=torch.stack(((pix%256+.5)/128-1,(pix//256+.5)/128-1),-1)
            local=F.grid_sample(grid,xy[None,:,None],align_corners=False,padding_mode='border')[0,:,:,0].mean(-1)
            observed.append(self.query(local[None].float())[0])
        generated=self.generate(torch.cat((pooled,torch.stack(observed)),-1)).to(q.dtype)
        result=dict(support);mapping=list(range(ns));new_sources=[pixels];new_sp=[sp]
        for j,pix in enumerate(sources):
            new_sources.append(pix);new_sp.append(torch.full_like(pix,ns+j));mapping.append(q.shape[1]+j)
        result.update(source_indices=torch.cat(new_sources).detach(),source_superpoint_ids=torch.cat(new_sp).detach(),
            num_superpoints=ns+len(chosen),query_indices=torch.tensor(mapping,device=q.device),generated_indices=tuple(range(q.shape[1],q.shape[1]+len(chosen))))
        self.stats['generated_queries']=len(chosen)
        return torch.cat((q,generated[None]),1),torch.cat((pos,torch.zeros_like(generated)[None]),1),result
```

### ugo_model.py

[源码](../reconstruction_guided_understanding_frozen89557_20261208_v1/ugo_model.py)；SHA256：`3d9d4fc217c5dd80c52245f65bc1faddba693a81e7051c85e570388cb9e0a432`。

```python
import torch
from streamid.model import Model as OriginalModel
from streamid.ome import record_from_frame
from streamid.identity import ObjectMemory
from streamid.rendering import context_mask_nms,assemble,global_channels
from streamid.sequential_front import merge_frame_results
from streamid.gaussian_geometry import gs_metadata

class GuidedModel(OriginalModel):
    """Both training history and inference history are prior RGB-only predicted scenes."""
    def forward_frame(self,images):
        with torch.no_grad():
            geometry=self.backbone(images,streaming=True);reconstruction=self.reconstruction(geometry)
        guide=getattr(self.objects,'history_guidance',None)
        if guide:
            guide.set_context(self.scene_records,reconstruction,geometry,self.ome,self.renderer,self.reconstruction)
        objects=self.objects(geometry,reconstruction['anchor_source'].detach(),reconstruction['object_superpoint_clouds'])
        if guide:guide.context=None
        return dict(geometry=geometry,**reconstruction,**objects)

    @torch.no_grad()
    def append_predicted(self,result):
        """Discrete causal history building only; no GT labels accepted."""
        c=self.c;features=result['object_tokens'][0,0];p=result['class_logits'][0,0].softmax(-1)
        confidence,classes=p.max(-1);membership=result['gaussian_membership'][0,0]
        k=result['geometry']['intrinsics'].clone();k[...,:2,:]*=c.image_size/c.backbone_size
        render=self.renderer(result['gaussians'][:,0],membership[None],result['geometry']['c2w'],k)
        meta=result['query_support'][0];thing=result['query_valid'][0,0].clone();thing[list(meta['stuff_indices'])]=False
        eligible,_=context_mask_nms(p,render['masks'][0,0],render['alpha'][0,0,0],thing,c.mask_nms_iou)
        local=assemble(render['masks'][0],render['alpha'][0],p,thing,meta['stuff_indices'],eligible)
        kept=local['kept'];out=self.identity.runtime(features[kept],self.memory);chosen,_=self.identity.assign(out,self.memory.used)
        ids=torch.full_like(classes,-1);ids[kept]=chosen
        votes=p[:,:20].clone();votes[:,:2]=0
        self.memory.append(features,ids,kept,votes,confidence,self.time)
        active=kept.clone();active[list(meta['stuff_indices'])]=True
        channels=global_channels(membership,classes,ids,c.id_slots,active)
        record=record_from_frame(result,0,channels,c.children,c.ome_median_iterations)
        record={key:value.detach() for key,value in record.items()}
        self.scene_records,_,_=self.ome.append(self.scene_records,record,self.reconstruction);self.time+=1

    def forward(self,images,streaming=False):
        if streaming:return self.forward_frame(images)
        assert images.shape[0]==1 and images.shape[1]==2
        self.reset();rows=[];counts=[]
        # All history is generated causally, detached and prediction-only, common to U0-U3.
        try:
            for t in range(images.shape[1]):
                row=self.forward_frame(images[:,t:t+1]);rows.append(row);counts.extend(self.objects.last_query_counts)
                if t+1<images.shape[1]:self.append_predicted(row)
            result=merge_frame_results(rows)
        finally:self.reset()
        self.objects.last_query_counts=counts
        return result

    def train(self,mode=True):
        super().train(mode)
        for module in [self.backbone,self.reconstruction,self.ome,self.identity]:module.eval()
        return self
```

### source/streamid/objects.py

[源码](../reconstruction_guided_understanding_frozen89557_20261208_v1/source/streamid/objects.py)；SHA256：`98556a0f01577699a075b26904ce93d799a84e0c119b8e3dff2971f358865000`。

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
            if getattr(self,'history_guidance',None):
                q,pos,support=self.history_guidance.generate_queries(q,pos,self.last_query_support[0],anchor_source[0,j],memory[j:j+1],clouds[j])
                self.last_query_support[0]=support
            self.last_query_counts.extend(counts);supports.append(self.last_query_support[0]);mem=memory[j:j+1];nq=q.shape[1]
            for layer in self.layers:
                if c.checkpoint_blocks and self.training and torch.is_grad_enabled():q=checkpoint(layer,q,mem,pos,use_reentrant=False)
                else:q=layer(q,mem,pos)
            if getattr(self,'history_guidance',None):
                centers=self.last_centers
                extra=q.shape[1]-len(centers)
                if extra:
                    # Current observed supports for generated queries define query positions.
                    sup=self.last_query_support[0];new=[]
                    for group in range(counts[0],sup['num_superpoints']):
                        pixels=sup['source_indices'][sup['source_superpoint_ids']==group]
                        point=clouds[j]['points'];source=clouds[j]['source_indices'];source_to_point=clouds[j]['source_to_point']
                        select=torch.isin(source,pixels)
                        new.append(point[source_to_point[select]].mean(0) if select.any() else centers.mean(0))
                    centers=torch.cat((centers,torch.stack(new)))
                refined=self.history_guidance.refine(q[0],centers)
                stuff=self.last_query_support[0]['stuff_indices']
                mask=torch.ones(q.shape[1],device=q.device,dtype=torch.bool);mask[list(stuff)]=False
                q=torch.where(mask[None,:,None],refined[None].to(q.dtype),q)
            logits=torch.einsum('bnd,bqd->bnq',F.normalize(self.anchor_projection(anchor_memory[j:j+1]),dim=-1),F.normalize(self.object_projection(q),dim=-1))*self.logit_scale.exp().clamp(max=100)
            if getattr(self,'history_guidance',None):
                completed=self.history_guidance.complete(q[0],logits[0],anchor_source[0,j])[None]
                mask=torch.ones(q.shape[1],device=q.device,dtype=torch.bool);mask[list(self.last_query_support[0]['stuff_indices'])]=False
                logits=torch.where(mask[None,None,:],completed,logits)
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
            self.last_centers=torch.cat((pooled['centers'][0],pooled['centers'][0].mean(0,keepdim=True).expand(2,-1))).detach()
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

### common.py

[源码](../reconstruction_guided_understanding_frozen89557_20261208_v1/common.py)；SHA256：`7505c5d7e37a0e62c33a52c8596ae60db47e1cb62057e29ae4aca4bdfed9ac66`。

```python
import json,hashlib,random
from pathlib import Path
import numpy as np
import torch
from streamid.config import Config
from streamid.distilled_backbone import DistilledStreamVGGT
from streamid.rendering import Renderer
from streamid.runtime import prepare_renderer
from streamid.history_understanding import HistoryUnderstanding
from ugo_model import GuidedModel
ROOT=Path(__file__).resolve().parent
BASE=Path('/space/mawb/streamvggt_novelcamgrad_multidistill_20261206_v1')
VARIANTS=['U0','U1','U2','U3']
def write(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def seed():
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
def load(variant,device='cuda',trained=False):
    seed();ck=torch.load(BASE/'run/checkpoints/step_004172/model.pt',map_location='cpu',weights_only=False,mmap=True)
    assert ck['step']==4172 and ck['epoch']==4
    c=Config(**ck['config']);pin=json.loads((ROOT/'OFFICIAL_WEIGHTS.json').read_text())
    backbone=DistilledStreamVGGT(pin['path'],pin['sha256'],size=c.backbone_size)
    model=GuidedModel(c,backbone)
    expected={k for k in model.state_dict() if not k.startswith('backbone.teacher.')};assert set(ck['model'])==expected
    missing=model.load_state_dict(ck['model'],strict=False);assert not missing.unexpected_keys and all(k.startswith('backbone.teacher.') for k in missing.missing_keys)
    b0c_path=ROOT/'reference/B0c.pt';original_receipt=json.loads((ROOT/'reference/RIA_TRAIN_COMPLETE.json').read_text())
    assert sha(b0c_path)==original_receipt['checkpoints']['B0c']
    idck=torch.load(b0c_path,map_location='cpu',weights_only=False);assert idck['variant']=='B0c' and idck['step']==4172
    model.identity.load_state_dict(idck['head'],strict=True)
    del ck,idck
    model.requires_grad_(False)
    # User scope: every original parameter remains frozen.
    if variant!='U0':model.objects.history_guidance=HistoryUnderstanding(c,variant)
    if trained and variant!='U0':
        receipt=json.loads((ROOT/f'run/{variant}/COMPLETE.json').read_text());assert receipt['updates']==500
        p=Path(receipt['checkpoint']);assert sha(p)==receipt['sha256']
        state=torch.load(p,map_location='cpu',weights_only=False);assert state['variant']==variant and state['step']==500
        expected={n for n,p in model.objects.named_parameters() if p.requires_grad}
        assert set(state['trainable_objects'])==expected
        model.objects.load_state_dict(state['trainable_objects'],strict=False)
    model.to(device)
    if str(device)!='cpu':prepare_renderer();model.renderer=Renderer(c.image_size)
    return model.eval()
def frozen_hash(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad or name.startswith('backbone.teacher.'):continue
        h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
```

### train.py

[源码](../reconstruction_guided_understanding_frozen89557_20261208_v1/train.py)；SHA256：`cc9c86f897298d5c47ed4d09d0cbe04aa301dad92a2c2c01b3de52480bf9a5b2`。

```python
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

def objective(model,batch):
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
    return total,dict(**{key:float(v.detach()) for key,v in terms.items()},novel_mask_bce=float(nb),novel_mask_dice=float(nd),global_mask_bce=float(gb),global_mask_dice=float(gd),queries=[int(x.sum()) for x in result['query_valid'][0]],history_stats=dict(getattr(getattr(model.objects,'history_guidance',None),'stats',{}))),result

def trainable_state(model):return {name:p.detach().cpu() for name,p in model.objects.named_parameters() if p.requires_grad}

def save(run,model,optimizer,step,epoch,offset,rank,world):
    folder=run/'checkpoints'/f'step_{step:06d}';folder.mkdir(parents=True,exist_ok=True)
    names={id(p):name for name,p in model.named_parameters()}
    partition=[[names[id(p)] for p in group['params']] for group in optimizer.optim.param_groups]
    atomic_save(dict(optimizer=cpu(optimizer.optim.state_dict()),partition=partition,step=step,world=world,rank=rank,
        python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),folder/f'rank{rank}.pt')
    if rank==0:atomic_save(dict(trainable_objects=trainable_state(model),step=step,epoch=epoch,offset=offset,variant=run.name,world=world),folder/'objects.pt')
    dist.barrier()
    if rank==0:
        write(run/'CHECKPOINT.json',dict(step=step,epoch=epoch,offset=offset,world=world,directory=str(folder)))
        # Only delete older checkpoints of THIS new run after the new one is committed.
        import shutil
        for old in (run/'checkpoints').glob('step_*'):
            if old.name>=folder.name or old.is_symlink():continue
            assert old.resolve().parent==(run/'checkpoints').resolve() and not any(p.is_symlink() for p in old.rglob('*'))
            shutil.rmtree(old)
    dist.barrier()

def main():
    variant=sys.argv[1];assert variant in VARIANTS;smoke='--smoke' in sys.argv
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(4)
    dist.init_process_group('nccl',timeout=datetime.timedelta(hours=8));seed()
    run=ROOT/('validation/smoke' if smoke else 'run')/variant;run.mkdir(parents=True,exist_ok=True);step=0
    try:
        startup=startup_state(run,rank,dist)
        if startup['mode']=='complete':
            receipt=startup['receipt'];assert receipt['updates']==500 and sha(receipt['checkpoint'])==receipt['sha256'];return
        if not smoke:
            gate=json.loads((ROOT/'validation/GPU_GATE_COMPLETE.json').read_text());assert gate['passed']
        model=load(variant);model.train();frozen_before=frozen_hash(model)
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for n,p in named]
        assert named and all(n.startswith('objects.history_guidance.') for n,p in named) and all(not p.requires_grad for p in model.identity.parameters())
        groups=[dict(params=[p for n,p in named if (p.ndim>1)==decay],weight_decay=.05 if decay else 0.) for decay in [True,False]]
        optimizer=ZeroRedundancyOptimizer(groups,optimizer_class=torch.optim.AdamW,lr=1e-4,betas=(.9,.95),eps=1e-8,foreach=False)
        protocol=json.loads((ROOT/'DATA_PROTOCOL.json').read_text());assert sha(protocol['manifest'])==protocol['sha256']
        dataset=SequenceDataset(protocol['manifest'],'train',ROOT/'runtime/data_cache');assert len(dataset)==8337
        sampler=DistributedSampler(dataset,num_replicas=world,rank=rank,shuffle=True,seed=42,drop_last=False);assert len(sampler)*4==4172
        epoch0=offset=0
        if startup['mode']=='resume':
            receipt=startup['receipt'];folder=Path(receipt['directory']);assert receipt['world']==world
            ck=torch.load(folder/'objects.pt',map_location='cpu',weights_only=False,mmap=True)
            expected={n for n,p in model.objects.named_parameters() if p.requires_grad};assert set(ck['trainable_objects'])==expected
            model.objects.load_state_dict(ck['trainable_objects'],strict=False)
            local=torch.load(folder/f'rank{rank}.pt',map_location='cpu',weights_only=False)
            names={id(p):n for n,p in model.named_parameters()};assert local['partition']==[[names[id(p)] for p in g['params']] for g in optimizer.optim.param_groups]
            optimizer.optim.load_state_dict(local['optimizer']);random.setstate(local['python']);np.random.set_state(local['numpy']);torch.set_rng_state(local['cpu']);torch.cuda.set_rng_state(local['cuda'])
            step=ck['step'];epoch0=ck['epoch'];offset=ck['offset'];assert step==local['step']==receipt['step'];del ck,local
        else:assert startup['mode']=='fresh'
        initial={n:p.detach().clone() for n,p in named} if smoke else None
        if rank==0:write(run/'STARTED.json',dict(variant=variant,updates=500,world=8,epochs_budget=None,windows=8337,update_budget=500,seed=42,frozen_sha256=frozen_before,trainable=[n for n,p in named],trainable_parameters=sum(p.numel() for p in params),resume_step=step))
        tick=time.time()
        for epoch in range(epoch0,4):
            sampler.set_epoch(epoch)
            for position,index in enumerate(sampler):
                if epoch==epoch0 and position<offset:continue
                batch=move_batch(dataset[index],'cuda');optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:group['lr']=schedule(step,500)['lr']
                torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                loss,details,result=objective(model,batch);loss.backward();average_gradients(params,world)
                assert all(p.grad is None for n,p in model.named_parameters() if not p.requires_grad)
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
                norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm);optimizer.step();step+=1
                row=dict(step=step,epoch=epoch,position=position,index=int(index),loss=float(loss),gradient_norm=float(norm),seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),details=details)
                with (run/f'train_rank{rank}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                if smoke and step>=3:
                    changed=[n for n,p in named if not torch.equal(p,initial[n])]
                    assert changed and all(n.startswith('objects.history_guidance.') for n in changed)
                    assert frozen_hash(model)==frozen_before
                    dest=run/f'roundtrip_rank{rank}.pt';atomic_save(trainable_state(model),dest);reloaded=torch.load(dest,map_location='cpu',weights_only=False)
                    assert all(torch.equal(reloaded[n],p.detach().cpu()) for n,p in model.objects.named_parameters() if p.requires_grad)
                    model.eval();model.reset()
                    with torch.no_grad():
                        f0=model.step(batch['inputs']['images'][:1]);f1=model.step(batch['inputs']['images'][1:2])
                    write(ROOT/f'validation/{variant}_TRAIN_rank{rank}.json',dict(passed=True,variant=variant,steps=3,changed=changed,frozen_unchanged=True,checkpoint_roundtrip=True,RGB_only_step=True,GPU=torch.cuda.get_device_name(),seconds=time.time()-tick))
                    dist.barrier();return
                del batch,loss,result;model.reset();gc.collect()
                if not smoke and (step%100==0 or position+1==len(sampler) or step==500):
                    ep,off=(epoch+1,0) if position+1==len(sampler) else (epoch,position+1)
                    save(run,model,optimizer,step,ep,off,rank,world)
                if not smoke and step>=500:break
            if not smoke and step>=500:break
        assert step==500 and frozen_hash(model)==frozen_before
        import hashlib
        head_hash=hashlib.sha256()
        for n,p in named:head_hash.update(n.encode());head_hash.update(p.detach().cpu().contiguous().numpy().tobytes())
        write(run/f'COMPLETE_rank{rank}.json',dict(passed=True,updates=step,world=world,frozen_unchanged=True,frozen_sha256=frozen_before,trainable_sha256=head_hash.hexdigest(),seconds=time.time()-tick))
        dist.barrier()
        if rank==0:
            checkpoint=run/'checkpoints/step_000500/objects.pt'
            assert all(json.loads((run/f'COMPLETE_rank{k}.json').read_text())['passed'] and json.loads((run/f'COMPLETE_rank{k}.json').read_text())['trainable_sha256']==head_hash.hexdigest() for k in range(8))
            write(run/'COMPLETE.json',dict(status='COMPLETED',variant=variant,updates=500,epochs_completed=None,world=8,checkpoint=str(checkpoint),sha256=sha(checkpoint),frozen_unchanged=True))
        dist.barrier()
    except Exception:write(run/f'FAILED_rank{rank}.json',dict(step=step,traceback=traceback.format_exc()));raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()
```

### evaluate.py

[源码](../reconstruction_guided_understanding_frozen89557_20261208_v1/evaluate.py)；SHA256：`06dd021a76e948116389fd43391a072ad0d8d50167d5c7204fe111e930d53662`。

```python
import os,sys,json,time,gc,traceback
import numpy as np
import torch
from common import ROOT,VARIANTS,load,seed,write,sha
from data_adapter import read_sample
import importlib.util
spec=importlib.util.spec_from_file_location('official_evaluation',ROOT/'evaluation/evaluate.py');official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
from selected_metrics import scope_metrics,aggregate
from rgb_metrics import RGBScorer
from ria_diagnostics import compact,annotate,measure
from streamid.losses import frame_loss
from streamid.rendering import context_mask_nms

@torch.no_grad()
def local_metrics(model,frames,semantic,instance):
    out=dict(gt_objects=0,candidate_recalled=0,kept_recalled=0,GT_omitted=0,raw_queries=0,kept_queries=0,reliable_kept=0,
        positive_queries=0,class_correct=0,mask_iou_sum=0.,mask_iou_count=0,GT_best_mask_iou_sum=0.,fragmented_gt=0,predicted_merges=0,generated_queries=0,generated_positive=0,generated_reliable=0,generated_only_recalled_GT=0)
    for t,f in enumerate(frames):
        c=model.c;render=f['local_render'];p=f['class_logits'][0,0].softmax(-1);meta=f['query_support'][0]
        match=frame_loss(f['class_logits'][0,0],render['masks'][0,0],semantic[t],instance[t],c,f['query_valid'][0,0],meta)
        thing=f['query_valid'][0,0].clone();thing[list(meta['stuff_indices'])]=False
        qi,ki=match['positive_queries'],match['positive_gt_columns'];gt=match['gt'];kept=f['local_prediction']['kept']
        out['gt_objects']+=len(gt['ids'])-2;out['raw_queries']+=int(thing.sum());out['kept_queries']+=int(kept.sum());out['positive_queries']+=len(qi)
        masks=(render['masks'][0,0]>=.5)&(render['alpha'][0,0,0]>.05)
        valid=gt['valid'];truth=gt['masks'][2:].bool();qix=thing.nonzero().flatten()
        if len(truth) and len(qix):
            pred=masks[qix];inter=(pred[:,None]&truth[None]&valid).flatten(2).sum(-1).float()
            union=((pred[:,None]|truth[None])&valid).flatten(2).sum(-1).clamp_min(1)
            iou=inter/union;classok=p[qix].argmax(-1)[:,None]==gt['classes'][2:][None]
            good=(iou>=.5)&classok
            recalled=good.any(0);kept_good=good&kept[qix,None]
            out['candidate_recalled']+=int(recalled.sum());out['kept_recalled']+=int(kept_good.any(0).sum());out['GT_omitted']+=int((~kept_good.any(0)).sum())
            out['GT_best_mask_iou_sum']+=float(iou.max(0).values.sum())
            out['fragmented_gt']+=int((kept_good.sum(0)>1).sum())
            # A single predicted mask substantially covering multipleGT objects.
            coverage=inter/truth.flatten(1).sum(-1)[None].clamp_min(1)
            out['predicted_merges']+=int(((coverage>=.5).sum(1)>1)[kept[qix]].sum())
            generated=torch.isin(qix,torch.tensor(meta.get('generated_indices',()),device=qix.device,dtype=torch.long))
            gen_recall=(good&generated[:,None]).any(0);base_recall=(good&(~generated)[:,None]).any(0)
            out['generated_only_recalled_GT']+=int((gen_recall&(~base_recall)).sum())
        generated=set(meta.get('generated_indices',()));out['generated_queries']+=len(generated)
        if len(qi):
            pred=masks[qi];target=gt['masks'][ki].bool();ious=((pred&target)&valid).flatten(1).sum(-1)/((pred|target)&valid).flatten(1).sum(-1).clamp_min(1)
            correct=p[qi].argmax(-1)==match['labels'][qi];reliable=correct&(ious>=.5)&kept[qi]
            out['class_correct']+=int(correct.sum());out['mask_iou_sum']+=float(ious.sum());out['mask_iou_count']+=len(qi);out['reliable_kept']+=int(reliable.sum())
            for j,q in enumerate(qi.tolist()):
                if q in generated:out['generated_positive']+=1;out['generated_reliable']+=int(reliable[j])
    return out

def main():
    variant=sys.argv[1];assert variant in VARIANTS;rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(local);torch.set_num_threads(2);seed();torch.use_deterministic_algorithms(True)
    run=ROOT/'evaluation/run'/variant;run.mkdir(parents=True,exist_ok=True);index=None
    try:
        if (run/f'COMPLETE_rank{rank}.json').exists():return
        model=load(variant,trained=True).eval().requires_grad_(False);scorer=RGBScorer('cuda')
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
        # Each variant lives in a separate process: no inactive-head memory or cross-arm RGB LRU.
        warmup=read_sample(0)
        with torch.no_grad():
            for j in warmup['context_positions']:model.step(warmup['RGB'][j:j+1].cuda())
        model.reset();del warmup
        original_step=model.step;frames=[];predictions=[]
        def tracked(image):
            with torch.no_grad():
                f=original_step(image)
                things=f['local_prediction']['kept'];unknown=f['object_tokens'][0,0,things]
                # Recover the actual pre-assignment probability row from emitted logits.
                lp=f['id_logits'][0,things].float();pnew=lp[:,-1].exp();words=(lp[:,:256].amax(0)>-9999).nonzero().flatten() if len(lp) else torch.empty(0,device=lp.device,dtype=torch.long)
                oldprob=lp[:,words].softmax(-1) if len(words) else lp.new_zeros(len(lp),0)
                predictions.append(dict(ids=f['global_ids'][things].detach().cpu(),p_new=pnew.detach().cpu(),words=words.cpu(),old_prob=oldprob.cpu(),gate_threshold=model.identity.threshold))
                frames.append(f);return f
        official.diagnose_frames=lambda *args,**kwargs:dict(legacy_teacher_forced_diagnostic_omitted=1)
        tick=time.time();indices=[]
        for index in range(rank,1860,world):
            path=run/f'records/{index:05d}.json'
            if path.exists():
                old=json.loads(path.read_text());assert old['index']==index and old['status']=='COMPLETED';indices.append(index);continue
            sample=read_sample(index);ctx=sample['context_positions'];frames=[];predictions=[]
            model.reset();model.reconstruction.sp_initializer.proposals.lru.clear()
            torch.cuda.empty_cache();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();model.step=tracked
            with torch.no_grad():outputs,legacy=official.render_sample(model,sample,'cuda')
            model.step=original_step;torch.cuda.synchronize();instrumented=time.perf_counter()-start
            semantic=torch.from_numpy(sample['GT_sem'][ctx].astype(np.int64)).cuda()-1;instance=torch.from_numpy(sample['GT_ins'][ctx].astype(np.int64)).cuda()
            local=local_metrics(model,frames,semantic,instance);identity=measure(annotate(model,frames,semantic,instance),predictions,model.c.id_slots)
            modes={};perceptual.cuda()
            for mode,out in outputs.items():
                scores=[scorer.frame(out['rgb'][j].float(),sample['RGB'][j].cuda(),sample['row']['target_ids'][j]) for j in range(6)]
                with torch.no_grad():lp=perceptual(out['rgb'].float().clamp(0,1)*2-1,sample['RGB'].cuda()*2-1).flatten().cpu().tolist()
                assert len(lp)==6
                for j in range(6):scores[j]['lpips']=lp[j]
                scopes={}
                for scope,pos in [('context2',ctx),('novel4',sample['novel_positions']),('all_target6',list(range(6)))]:
                    x=scope_metrics(out['semantic'][pos],out['instance'][pos],sample['GT_sem'][pos],sample['GT_ins'][pos]);x['rgb_frames']=[scores[j] for j in pos];scopes[scope]=x
                modes[mode]=dict(scopes=scopes,void=out['void'])
            trace=run/f'traces/{index:05d}.pt';trace.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(predictions=predictions,labels=annotate(model,frames,semantic,instance)),trace)
            del frames,outputs,out;perceptual.cpu();model.reset();model.reconstruction.sp_initializer.proposals.lru.clear();gc.collect();torch.cuda.empty_cache()
            # No diagnostic callback in deployed-step measurement.
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            with torch.no_grad():
                for j in ctx:
                    f=model.step(sample['RGB'][j:j+1].cuda());del f
            torch.cuda.synchronize();performance=dict(two_context_seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),instrumented_full_window_seconds=instrumented,
                understanding_parameter_bytes=sum(p.numel()*p.element_size() for p in model.objects.parameters()),extra_persistent_history_bytes=0,LPIPS_network_on_GPU_during_step_measurement=False)
            write(path,dict(status='COMPLETED',variant=variant,index=index,scan=sample['row']['scan'],modes=modes,local=local,identity=identity,performance=performance,trace_sha256=sha(trace)))
            indices.append(index);model.reset();del sample;gc.collect()
        write(run/f'COMPLETE_rank{rank}.json',dict(passed=True,variant=variant,indices=indices,world=world,GPU=torch.cuda.get_device_name(),seconds=time.time()-tick))
    except Exception:write(run/f'FAILED_rank{rank}.json',dict(index=index,traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
```

## 90244：Object-aware Retokenization

### source/streamid/retokenization.py

[源码](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/retokenization.py)；SHA256：`e155ee045aff67550894c89f178095e711d48937d0da9dae77eb338d944b9c50`。

```python
"""Causal object replacement from non-redundant predicted Gaussian support.

Discrete routing/coverage/budget are detached. Feature fusion and final decoding
remain differentiable through ALL source geometry/color tokens. No GT inputs.
"""
import math
import time
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .ome import ObjectMemoryExpansion, decode_records
from .gaussian_geometry import gs_metadata, scene_frame
from .admission import Admission, AdmissionConfig


def cat_records(records):
    return {k:torch.cat([r[k] for r in records],0) for k in records[0]}


@torch.no_grad()
def reliable_routes(channels, slots):
    x=channels.detach().float()
    val,idx=x.max(-1)
    top=x.topk(2,-1).values
    reliable=(val>=.05)&(idx<slots)&(top[:,0]-top[:,1]>=.01)&((x[:,:slots]>=.05).sum(-1)==1)
    return idx.masked_fill(~reliable,-1)


@torch.no_grad()
def support_anchors(record, count=None, coverage_factor=1.5):
    """Opacity-filtered, scale-relative voxel support + FPS; no bbox volume.

    Voxel size uses robust local parent radii and activated child scales, so a
    common change of predicted scene gauge changes positions/radii together.
    Empty/transparent geometry returns None and caller keeps the originals.
    """
    a=record['gs_attributes'].detach().float()
    x=a[...,:3].flatten(0,1);alpha=a[...,3].flatten()
    scale=a[...,4:7].sort(dim=-1,stable=True).values[...,1].flatten()
    good=torch.isfinite(x).all(-1)&torch.isfinite(scale)&(scale>0)&(alpha>=.01)
    if not good.any():return None
    x=x[good];alpha=alpha[good];scale=scale[good]
    positive=record['radii'].detach().float()
    positive=positive[torch.isfinite(positive)&(positive>0)]
    if not len(positive):return None
    # Trim extreme scale outliers without discarding isolated spatial support.
    width=torch.maximum(positive.median()/3,2*scale.median()).clamp_min(1e-8)
    origin=x.amin(0)
    cells=torch.floor((x-origin)/width).long()
    _,inv=torch.unique(cells,dim=0,return_inverse=True,sorted=True)
    mass=x.new_zeros(int(inv.max())+1).index_add_(0,inv,alpha)
    points=x.new_zeros(len(mass),3).index_add_(0,inv,x*alpha[:,None])/mass[:,None].clamp_min(1e-8)
    weight=mass.clamp(max=1)  # repeated observations cannot buy extra support
    maximum=len(record['tokens']) if count is None else int(count)
    if maximum<1:raise ValueError('Object needs at least one token')
    chosen=[];distance=points.new_full((len(points),),float('inf'))
    center=(points*weight[:,None]).sum(0)/weight.sum()
    far=((points-center).square().sum(-1)*weight).argmax()
    for j in range(min(maximum,len(points))):
        chosen.append(far)
        distance=torch.minimum(distance,(points-points[far]).square().sum(-1))
        if count is None and distance.max() <= (coverage_factor*width).square():break
        distance[torch.stack(chosen)]=-1
        far=distance.argmax()
    ix=torch.stack(chosen)
    if count is not None and len(ix)<count:
        # Fixed-budget arm must match exactly, even for coincident support.
        ix=ix.repeat(math.ceil(count/len(ix)))[:count]
    anchors=points[ix]
    nearest=torch.cdist(points,anchors).argmin(-1)
    local=points.new_zeros(len(ix)).scatter_reduce_(0,nearest,(points-anchors[nearest]).norm(dim=-1),reduce='amax',include_self=True)
    radii=torch.maximum(local,width.expand_as(local)).clamp(max=positive.quantile(.9)*3)
    radii=radii.clamp_min(float(width)*.1)
    coverage=(torch.cdist(points,anchors).amin(-1)<=coverage_factor*width).float()
    audit=dict(input_tokens=len(record['tokens']),output_tokens=len(anchors),valid_gaussians=len(x),occupied_voxels=len(points),voxel_width=float(width),support_coverage_fraction=float((coverage*weight).sum()/weight.sum()),max_support_distance_in_voxels=float(torch.cdist(points,anchors).amin(-1).max()/width),mean_radius=float(radii.mean()))
    return anchors,radii,audit


class ObjectRetokenization(ObjectMemoryExpansion):
    def __init__(self,c):
        super().__init__(c)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261207)
            self.anchor_query=nn.Sequential(nn.Linear(4,c.ome_dim),nn.GELU(),nn.Linear(c.ome_dim,c.ome_dim))
        self.fusion=ObjectMemoryExpansion(c)
        self.variant=getattr(c,'retoken_variant','R0')
        self.last_objects=[]

    def _fuse(self,tokens,colors,channels,positions,attrs,mass,anchors,radii,origin,radius):
        # Shared no-grad budget probes and checkpoint recomputation must not
        # reuse autocast weights cached with different gradient provenance.
        device=tokens.device.type
        with torch.autocast(device,enabled=torch.is_autocast_enabled(device),dtype=torch.get_autocast_dtype(device),cache_enabled=False):
            return self._fuse_impl(tokens,colors,channels,positions,attrs,mass,anchors,radii,origin,radius)

    def _fuse_impl(self,tokens,colors,channels,positions,attrs,mass,anchors,radii,origin,radius):
        # Geometric pooling initializes novel queries; it does not select old
        # tokens. Every source remains a key/value in same-object attention.
        dist=torch.cdist(anchors.float(),positions.float()).square()
        local=(-dist/(2*radii.float()[:,None].square().clamp_min(1e-12))+mass.float().clamp_min(1e-6).log()[None]).softmax(-1)
        base=local.to(tokens.dtype)@tokens
        color_base=local.to(colors.dtype)@colors
        descriptors=self.fusion.group_encoder(attrs,positions,radius)
        group=local.to(descriptors.dtype)@descriptors
        coords=torch.cat(((anchors-origin)/radius,(radii/radius)[:,None]),-1)
        q=self.fusion.query(self.fusion.norm(base))+self.fusion.group_query(group)+self.anchor_query(coords.to(base.dtype))
        k=self.fusion.key(self.fusion.norm(tokens))+self.fusion.group_key(descriptors)
        def rotate(x,p):
            return self.fusion.rope(x[None,None],(p-origin)[None],((2/self.c.ome_rope_rho_ref)*radius).expand(1,len(p)),(24*radius).expand(1,len(p)))[0,0]
        q=rotate(q,anchors);k=rotate(k,positions)
        v=torch.cat((self.fusion.value(self.fusion.norm(tokens)),self.fusion.color_value(self.fusion.color_norm(colors))),-1)
        # Spatial locality is a soft bias. Distant same-object source tokens are
        # still present, rather than hard-truncated to nearest neighbors.
        bias=(-dist/(2*(radii[:,None]+radius*.05).square())+mass.clamp_min(1e-6).log()[None]).to(q.dtype)
        out=F.scaled_dot_product_attention(q[None,None],k[None,None],v[None,None],attn_mask=bias[None,None])[0,0]
        geo,col=out.chunk(2,-1)
        new=base+.1*self.fusion.token_gate.tanh()*self.fusion.token_out(geo)
        color=color_base+.1*self.fusion.color_gate.tanh()*self.fusion.color_out(col)
        # Independent sigmoid memberships retain their layout and gradients.
        membership=local.to(channels.dtype)@channels
        return new.to(tokens.dtype),color.to(colors.dtype),membership.to(channels.dtype)

    def append(self,records,current,reconstruction,context=None):
        self.last_objects=[]
        if self.variant=='R0':return super().append(records,current,reconstruction)
        zero=current['tokens'].sum()*0
        stats=dict(matched_tokens=0,updated_history_tokens=0,input_tokens=len(current['tokens']),retained_tokens=len(current['tokens']),retokenized_objects=0,replaced_source_tokens=0,generated_tokens=0,admitted_tokens=len(current['tokens']),protected_current=0)
        if not records:return records+[current],zero,stats
        old=cat_records(records)
        cr=reliable_routes(current['channels'],self.c.id_slots);hr=reliable_routes(old['channels'],self.c.id_slots)
        seen=(old['channels'].detach()[:,:self.c.id_slots]>=.05).any(0)
        new_ids=(current['channels'].detach()[:,:self.c.id_slots]>=.05).any(0)&(~seen)
        protected_new=(current['channels'].detach()[:,:self.c.id_slots][:,new_ids]>=.05).any(-1)
        cr[protected_new]=-1
        words=[w for w in torch.unique(cr[cr>=0]).tolist() if bool((hr==w).any())]
        if not words:return records+[current],zero,stats
        eligible=torch.zeros(len(cr),device=cr.device,dtype=torch.bool)
        for w in words:eligible|=(cr==w)
        stats['protected_current']=int((~eligible).sum())
        # The old OME path is a detached BUDGET PROBE only for R2/R3. Its
        # updated features never enter the retokenizer or persistent memory.
        if context is None:raise ValueError('Causal current RGB/camera required for budget probe')
        if self.variant=='R1':probe,_,base_stats=super().append(records,current,reconstruction)
        else:
            with torch.no_grad(),torch.autocast(current['tokens'].device.type,enabled=torch.is_autocast_enabled(current['tokens'].device.type),dtype=torch.get_autocast_dtype(current['tokens'].device.type),cache_enabled=False):probe,_,_=super().append(records,current,reconstruction)
        with torch.no_grad():
            controller=Admission(AdmissionConfig(mode='error_after',threshold=.75,diagnostic_before_after=False))
            selected,selstats=controller.apply(context['model'],records,probe,context['image'],context['geometry'],context['K'],new_object_ids=new_ids.nonzero().flatten().tolist())
            # Recover exact current selection by the unchanged anchor order.
            # Admission exposes its mask explicitly; never infer via float keys.
            keep=controller.last_keep.clone()
            keep|=~eligible
        stats['budget_probe_admitted']=int(keep.sum())
        if self.variant=='R1':
            updated=probe
            result=updated[:-1]+[{k:v[keep] for k,v in updated[-1].items()}]
            base_stats.update(stats);base_stats['admitted_tokens']=int(keep.sum());base_stats['retained_tokens']=int(keep.sum())
            return result,zero,base_stats
        if self.variant not in ['R2','R3']:raise ValueError(self.variant)
        drop_old=torch.zeros(len(hr),device=hr.device,dtype=torch.bool)
        drop_current=torch.zeros(len(cr),device=cr.device,dtype=torch.bool)
        output=[]
        origin,radius=scene_frame(torch.cat((old['gs_center'],current['gs_center'])),torch.cat((old['gs_mass'],current['gs_mass'])),self.c.ome_radius_floor)
        for word in words:
            hi=(hr==word).nonzero().flatten();ci=(cr==word).nonzero().flatten()
            source={k:torch.cat((old[k][hi],current[k][ci])) for k in current}
            target=len(hi)+int(keep[ci].sum())
            support=support_anchors(source,target if self.variant=='R2' else None,self.c.retoken_coverage_factor)
            if support is None:
                # Conservative, explicit fallback: preserve ALL original tokens.
                self.last_objects.append(dict(object_id=word,fallback='no_valid_support',input_tokens=len(hi)+len(ci),output_tokens=len(hi)+len(ci)))
                continue
            anchors,radii,audit=support
            args=(source['tokens'],source['color_tokens'],source['channels'],source['gs_center'],source['gs_attributes'],source['gs_mass'],anchors,radii,origin,radius)
            if self.c.checkpoint_blocks and self.training and torch.is_grad_enabled():tokens,colors,channels=checkpoint(self._fuse,*args,use_reentrant=False)
            else:tokens,colors,channels=self._fuse(*args)
            gs=reconstruction.decode_tokens(tokens[None],colors[None],anchors[None],radii[None])[0]
            row=dict(tokens=tokens,color_tokens=colors,channels=channels,anchors=anchors,radii=radii,**gs_metadata(gs,self.c.children,self.c.ome_median_iterations))
            assert bool((row['channels'].detach().argmax(-1)==word).all()),'Object identity lost during pooling'
            output.append(row);drop_old[hi]=True;drop_current[ci]=True
            audit.update(object_id=word,historical_tokens=len(hi),current_tokens=len(ci),matched_budget=target,budget_difference=len(tokens)-target)
            if not self.training:
                # Audit actual decoded support, separate from anchor coverage.
                if gs.is_cuda:torch.cuda.synchronize()
                audit_start=time.perf_counter()
                with torch.no_grad():
                    source_gs=source['gs_attributes'].reshape(-1,11)
                    valid_source=source_gs[source_gs[:,3]>=.01,:3]
                    valid_output=gs.detach()[gs.detach()[:,3]>=.01,:3]
                    if len(valid_source) and len(valid_output):
                        distance=torch.cat([torch.cdist(chunk,valid_output).amin(-1) for chunk in valid_source.split(256)])
                        audit['decoded_source_support_coverage']=float((distance<=self.c.retoken_coverage_factor*audit['voxel_width']).float().mean())
                        audit['decoded_support_mean_distance_voxels']=float(distance.mean()/audit['voxel_width'])
                    else:audit['decoded_source_support_coverage']=None
                if gs.is_cuda:torch.cuda.synchronize()
                audit['coverage_audit_seconds']=time.perf_counter()-audit_start
            self.last_objects.append(audit)
            stats['matched_tokens']+=len(ci);stats['updated_history_tokens']+=len(hi)
            stats['retokenized_objects']+=1;stats['replaced_source_tokens']+=len(hi)+len(ci);stats['generated_tokens']+=len(tokens)
        result=[];start=0
        for r in records:
            mask=~drop_old[start:start+len(r['tokens'])];start+=len(r['tokens'])
            if mask.any():result.append({k:v[mask] for k,v in r.items()})
        if (~drop_current).any():result.append({k:v[~drop_current] for k,v in current.items()})
        result+=output
        stats['retained_tokens']=sum(len(r['tokens']) for r in result)-len(old['tokens'])
        stats['admitted_tokens']=stats['retained_tokens']
        stats['total_tokens']=sum(len(r['tokens']) for r in result)
        stats['budget_difference']=stats['total_tokens']-(len(old['tokens'])+int(keep.sum()))
        return result,zero,stats
```

### frozen_common.py

[源码](../object_aware_retokenization_frozen_89557_20261208_retry3/frozen_common.py)；SHA256：`815966a42ae55cb53a4be6a07b10912f16abf5cd31c6799e1b3f035415fa9d39`。

```python
from pathlib import Path
import sys,random,json,hashlib,copy
import numpy as np
import torch
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
from streamid.config import Config
from streamid.distilled_backbone import DistilledStreamVGGT
from streamid.sequential_front import SequentialFrontModel
from streamid.rendering import Renderer
from streamid.runtime import prepare_renderer

PREFIXES=('ome.fusion.','ome.anchor_query.')
def is_new(name):return name.startswith(PREFIXES)
def seed():
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
def configure_frozen(model,train=True):
    model.requires_grad_(False)
    model.ome.fusion.requires_grad_(train and model.ome.variant in ['R2','R3'])
    model.ome.anchor_query.requires_grad_(train and model.ome.variant in ['R2','R3'])
    model.train(train)
    # Frozen frontend/heads are deterministic feature producers. The original
    # OME parameters stay frozen even though its owner dispatches training.
    for module in [model.backbone,model.reconstruction,model.objects,model.identity]:module.eval()
    return model
def frozen_digest(model,include_teacher=False):
    h=hashlib.sha256();count=0
    for n,v in model.state_dict().items():
        if is_new(n) or (n.startswith('backbone.teacher.') and not include_teacher):continue
        h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes());count+=1
    return dict(sha256=h.hexdigest(),tensors=count,teacher_excluded=not include_teacher,teacher_pinned_frozen=True)
def load_model(arm,device='cuda',trained=False):
    seed();prepare_renderer()
    base=json.loads((R/'BASE_SOURCE.json').read_text());pin=json.loads((R/'OFFICIAL_WEIGHTS.json').read_text())
    state=torch.load(base['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    assert state['step']==4172 and state['official_sha256']==pin['sha256'] and state['world']==8
    config=dict(state['config'],retoken_variant=arm,frozen_retoken_only=True)
    c=Config(**config);model=SequentialFrontModel(c,DistilledStreamVGGT(pin['path'],pin['sha256'],size=c.backbone_size))
    missing=model.load_state_dict(state['model'],strict=False)
    allowed={n for n in model.state_dict() if n.startswith('backbone.teacher.') or is_new(n)}
    assert not missing.unexpected_keys and set(missing.missing_keys)==allowed
    # Only NEW fusion tensors copy the baseline OME as initialization. Original
    # OME remains independent, frozen and exact for R0/R1/budget probes.
    ome={n:v for n,v in model.ome.state_dict().items() if not n.startswith(('fusion.','anchor_query.'))}
    model.ome.fusion.load_state_dict(ome,strict=True)
    for n,p in model.ome.fusion.named_parameters():
        source=dict(model.ome.named_parameters())[n]
        assert p.data_ptr()!=source.data_ptr() and torch.equal(p,source)
    del state
    if trained and arm in ['R2','R3']:
        receipt=json.loads((R/'run'/arm/'CHECKPOINT.json').read_text());assert receipt['step']==4172
        checkpoint=torch.load(receipt['directory']+'/new_modules.pt',map_location='cpu',weights_only=False)
        expected={n for n in model.state_dict() if is_new(n)}
        assert set(checkpoint['new_model'])==expected
        status=model.load_state_dict(checkpoint['new_model'],strict=False)
        assert not status.unexpected_keys and set(status.missing_keys)==set(model.state_dict())-expected
        del checkpoint
    model=model.to(device);model.renderer=Renderer(c.image_size)
    configure_frozen(model,False)
    return model

def new_state(model):return {n:v.detach().cpu() for n,v in model.state_dict().items() if is_new(n)}
def rng():return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
def restore(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state(s['cuda'])
```

### source/streamid/model.py

[源码](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/model.py)；SHA256：`9f3363856145f29b1b63ed5b9a4881acba5da36d1845782ad9129f5646c4fb7e`。

```python
import torch
from torch import nn
from .reconstruction import Reconstruction
from .objects import Objects
from .identity import Identity,ObjectMemory,assign_words
from .explicit_identity import ExplicitIdentity
from .rendering import global_channels,context_mask_nms,assemble,panoptic
from .ome import ObjectMemoryExpansion,record_from_frame,decode_records
from .retokenization import ObjectRetokenization


class Model(nn.Module):
    def __init__(self,c,backbone,renderer=None):
        super().__init__();self.c=c
        self.backbone=backbone;self.renderer=renderer
        self.reconstruction=Reconstruction(c);self.objects=Objects(c)
        legacy=Identity(c);self.identity=ExplicitIdentity(c,legacy.input_projection.state_dict());del legacy
        self.ome=ObjectRetokenization(c)
        self.reset()

    def reset(self):
        self.backbone.reset()
        self.memory=ObjectMemory();self.scene_frames=[];self.scene_records=[];self.time=0
        if hasattr(self,'admission'):self.admission.reset()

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
        new_words=set(ids[things].tolist())-self.memory.used
        new_count=len(new_words)
        # No-object and Stuff never enter ordinary identity memory.
        # Vote only among Thing classes for assigned instance IDs.
        class_distribution=p[:,:20].clone();class_distribution[:,:2]=0
        # Keep the original Thing probabilities, including their noobj deficit.
        self.memory.append(features[0],ids,things,class_distribution,confidence,self.time)
        channels=global_channels(membership[0],classes,ids,c.id_slots,active)[None]
        # Keep each emitted frame immutable; OME updates functional scene records.
        # All arms keep scalar frame logs; the scene has one authoritative
        # latent store, without redundant retained debug copies of GS/tokens.
        frame=dict(time=self.time,input_tokens=c.tokens_per_frame)
        record=record_from_frame(result,0,channels[0],c.children,c.ome_median_iterations)
        previous=self.scene_records
        updated,_,self.ome_stats=self.ome.append(previous,record,self.reconstruction,context=dict(model=self,image=image,geometry=geometry,K=k))
        self.ome_stats.setdefault('admitted_tokens',len(record['tokens']))
        self.ome_stats['objects']=list(self.ome.last_objects)
        if hasattr(self,'admission'):
            self.scene_records,admission_stats=self.admission.apply(self,previous,updated,image,geometry,k,new_object_ids=new_words)
            self.ome_stats.update(admission_stats)
            self.ome_stats['retained_tokens']=admission_stats['admitted_tokens']
            frame.update(admitted_tokens=admission_stats['admitted_tokens'])
        else:self.scene_records=updated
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
            geometry={name:result['geometry'][name][:,t:t+1] for name in ['depth','depth_confidence','c2w','intrinsics']}
            K=geometry['intrinsics'].clone();K[...,:2,:]*=self.c.image_size/self.c.backbone_size
            image=result['geometry']['input_rgb'][:,t]
            records,_,stats=self.ome.append(records,current,self.reconstruction,context=dict(model=self,image=image,geometry=geometry,K=K))
            scene=decode_records(self.reconstruction,records,self.c.children)
            if self.ome.variant=='R0':assert scene['num_tokens']==(t+1)*self.c.tokens_per_frame
            if self.training and getattr(self.c,'frozen_retoken_only',False):
                # An unmatched scene has no mechanism to train; a zero-only
                # graph edge keeps all-rank synchronization without updating
                # frozen modules or inventing a reconstruction gradient.
                scene['gaussians']=scene['gaussians']+sum(p.sum()*0 for p in self.ome.parameters() if p.requires_grad)
            scenes.append(scene);statistics.append(stats)
        metrics={key:sum(s.get(key,0) for s in statistics) for key in statistics[0] if isinstance(statistics[0][key],(int,float))}
        metrics['scene_tokens']=scenes[-1]['num_tokens']
        return scenes,metrics
```

### train_frozen.py

[源码](../object_aware_retokenization_frozen_89557_20261208_retry3/train_frozen.py)；SHA256：`fbb16e07bd6ea77c71c4a72dbd6905a3a59bc0dd39b051f3fd8167de7d37ca6d`。

```python
from pathlib import Path
import sys,os,json,time,argparse,traceback,datetime,gc
import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.optim import ZeroRedundancyOptimizer
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
from frozen_common import *
from streamid.data import SequenceDataset,move_batch,sha
from streamid.training import step
from streamid.formal_train import average_gradients,aggregate,write
from streamid.recipe import parameter_groups
from streamid.logging import Logger
from streamid.checkpoint_shards import cpu,atomic_save,atomic_json

def save(run,model,optimizer,current,epoch,offset,baseline):
    rank=dist.get_rank();world=dist.get_world_size()
    optimizer.zero_grad(set_to_none=True)
    directory=run/'checkpoints'/f'step_{current:06d}';directory.mkdir(parents=True,exist_ok=True)
    names={id(p):n for n,p in model.named_parameters()}
    partition=[[names[id(p)] for p in g['params']] for g in optimizer.optim.param_groups]
    assert all(is_new(n) for group in partition for n in group)
    atomic_save(dict(optimizer=cpu(optimizer.optim.state_dict()),partition=partition,rng=cpu(rng()),step=current,epoch=epoch,offset=offset,rank=rank,world=world),directory/f'rank{rank}.pt')
    if rank==0:atomic_save(dict(new_model=new_state(model),step=current,arm=model.ome.variant,baseline_digest=baseline,initialization_job=89557,initialization_step=4172),directory/'new_modules.pt')
    dist.barrier()
    if rank==0:atomic_json(dict(step=current,epoch=epoch,offset=offset,budget=4172,directory=str(directory),world=world,only_new_modules=True,baseline_digest=baseline),run/'CHECKPOINT.json')
    dist.barrier()

def resume(run,model,optimizer,baseline):
    rank=dist.get_rank();receipt=json.loads((run/'CHECKPOINT.json').read_text());assert receipt['world']==8 and receipt['baseline_digest']==baseline
    directory=Path(receipt['directory']);checkpoint=torch.load(directory/'new_modules.pt',map_location='cpu',weights_only=False)
    assert checkpoint['baseline_digest']==baseline
    expected={n for n in model.state_dict() if is_new(n)};assert set(checkpoint['new_model'])==expected
    model.load_state_dict(checkpoint['new_model'],strict=False)
    local=torch.load(directory/f'rank{rank}.pt',map_location='cpu',weights_only=False)
    names={id(p):n for n,p in model.named_parameters()};partition=[[names[id(p)] for p in g['params']] for g in optimizer.optim.param_groups]
    assert partition==local['partition'];optimizer.optim.load_state_dict(local['optimizer']);restore(local['rng'])
    return receipt['step'],receipt['epoch'],receipt['offset']

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['R2','R3'],required=True);p.add_argument('--stage',choices=['gate','train'],required=True);a=p.parse_args()
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(4)
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=15))
    run=R/('validation' if a.stage=='gate' else 'run')/a.arm;run.mkdir(parents=True,exist_ok=True)
    current=0;logger=None
    try:
        assert not (run/'COMPLETE.json').exists()
        if a.stage=='train':
            for arm in ['R2','R3']:
                for k in range(8):
                    g=json.loads((R/'validation'/arm/f'GATE_rank{k}.json').read_text());assert g['passed'] and g['original_parameters_bitwise_unchanged'] and g['source_seal']==sha(R/'SOURCE_SHA256SUMS')
        protocol=json.loads((R/'DATA_PROTOCOL.json').read_text());assert sha(protocol['manifest'])==protocol['sha256']
        dataset=SequenceDataset(protocol['manifest'],'train',R/'runtime/cache/data')
        sampler=DistributedSampler(dataset,num_replicas=8,rank=rank,shuffle=True,seed=42,drop_last=False)
        assert len(dataset)==8337 and len(sampler)*4==4172
        model=load_model(a.arm);configure_frozen(model,True)
        parameters=[p for p in model.parameters() if p.requires_grad]
        names=[n for n,p in model.named_parameters() if p.requires_grad]
        assert names and all(is_new(n) for n in names)
        baseline=frozen_digest(model)
        before={n:v.detach().cpu().clone() for n,v in model.state_dict().items() if is_new(n)}
        write(run/f'PARAMETER_FREEZE_rank{rank}.json',dict(passed=True,trainable_names=names,trainable_parameters=sum(p.numel() for p in parameters),frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),original_OME_frozen=True,decoder_parameters_frozen=True,decoder_autograd_enabled=True,baseline_digest=baseline,teacher_parameters_frozen=all(not p.requires_grad for p in model.backbone.teacher.parameters())))
        optimizer=ZeroRedundancyOptimizer(parameter_groups(model),optimizer_class=torch.optim.AdamW,lr=1e-4,betas=(.9,.95),eps=1e-8,foreach=False)
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
        epoch0=offset=0
        if a.stage=='train' and (run/'CHECKPOINT.json').exists():current,epoch0,offset=resume(run,model,optimizer,baseline)
        model.audit_frozen_gradients=a.stage=='gate'
        head_grads=[]
        def watch(module,args,output):
            if output.requires_grad:
                output.register_hook(lambda grad:head_grads.append(float(grad.detach().float().norm())))
        hooks=[model.reconstruction.geometry_head.register_forward_hook(watch),model.reconstruction.appearance_head.register_forward_hook(watch)]
        if rank==0:
            logger=Logger(run,resume_step=current if current else None)
            write(run/'STARTED.json',dict(stage=a.stage,arm=a.arm,training='new modules only',initialization_job=89557,initialization_step=4172,budget=4172,epochs=4,world=8,train_windows=8337,config=model.c.to_dict(),original_parameters_frozen=True,only_new_modules_optimized=True,baseline_digest=baseline,source_seal=sha(R/'SOURCE_SHA256SUMS')))
        
        if current==0:seed()
        start=time.time();compression_steps=render_grad_steps=0
        for epoch in range(epoch0,4):
            sampler.set_epoch(epoch)
            for position,index in enumerate(sampler):
                if epoch==epoch0 and position<offset:continue
                batch=move_batch(dataset[index],'cuda');head_grads.clear()
                schedule_index=[0,1400,2100][current] if a.stage=='gate' else current
                row,details=step(model,batch,optimizer,perceptual,gradient_sync=lambda:average_gradients(parameters,8),update_index=schedule_index,total_updates=4172,rgb_gradient_audit=False)
                current+=1
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                assert all(is_new(n) for n,p in model.named_parameters() if p.requires_grad)
                generated=row.get('ome/generated_tokens',0)>0
                if generated:
                    assert row['grad/ome']>0
                    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.ome.fusion.group_encoder.parameters())
                    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.ome.anchor_query.parameters())
                    assert any(v>0 for v in head_grads),'Frozen decoder lost input gradient'
                    render_grad_steps+=1
                compression_steps+=int(row['memory/num_reconstruction_tokens']<2048)
                row.update({'frozen/original_gradients_absent':1.,'frozen/decoder_output_grad_L2':sum(head_grads),'frozen/new_parameters_only':1.,'grad/new_fusion_group_encoder':sum(float(p.grad.float().square().sum()) for p in model.ome.fusion.group_encoder.parameters() if p.grad is not None)**.5})
                if a.stage=='gate':write(run/f'STEP_{current}_rank{rank}.json',dict(passed=True,step=current,index=index,metrics=row,objects=model.ome.last_objects))
                merged=aggregate(row)
                if logger:logger.add(current,dict(merged,epoch=epoch+1,elapsed_seconds=time.time()-start))
                del batch,details,row
                if a.stage=='gate' and current==3:break
                if a.stage=='train' and (current==1 or current%250==0 or position+1==len(sampler)):
                    ne,no=(epoch+1,0) if position+1==len(sampler) else (epoch,position+1)
                    save(run,model,optimizer,current,ne,no,baseline)
            if a.stage=='gate':break
        for h in hooks:h.remove()
        final=frozen_digest(model);assert final==baseline,'Frozen original tensors changed'
        changed=[n for n,v in model.state_dict().items() if is_new(n) and not torch.equal(v.cpu(),before[n])]
        observed=torch.tensor([compression_steps,render_grad_steps],device='cuda');dist.all_reduce(observed)
        if a.stage=='gate':
            assert (observed>0).all()
            if render_grad_steps:assert any(n.startswith('ome.anchor_query.') for n in changed) and any(n.startswith('ome.fusion.group_encoder.') for n in changed)
            save(run,model,optimizer,3,0,3,baseline)
            expected={n:v.detach().cpu().clone() for n,v in model.state_dict().items() if is_new(n)}
            restored,_,_=resume(run,model,optimizer,baseline);assert restored==3
            assert all(torch.equal(v.cpu(),expected[n]) for n,v in model.state_dict().items() if is_new(n))
            optimizer.zero_grad(set_to_none=True);del optimizer;model.zero_grad(set_to_none=True);model.requires_grad_(False);gc.collect();torch.cuda.empty_cache()
            from eval_retoken import evaluate_case,short_sequence
            model.eval();report=evaluate_case(model,short_sequence(rank),a.arm,perceptual)
            assert report['status']=='COMPLETED'
            if a.arm=='R2':
                total=report['frames'][-1]['cumulative_tokens'];model.ome.variant='R1'
                control=evaluate_case(model,short_sequence(rank),'R1_at_R2_weights',perceptual)
                assert total==control['frames'][-1]['cumulative_tokens'];model.ome.variant=a.arm
            assert frozen_digest(model)==baseline
            write(run/f'GATE_rank{rank}.json',dict(passed=True,arm=a.arm,rank=rank,world=8,steps=3,original_parameters_bitwise_unchanged=True,original_parameters_gradient_absent=True,new_parameters_changed=changed,actual_compressed_steps_all_ranks=int(observed[0]),actual_render_gradient_steps_all_ranks=int(observed[1]),frozen_decoder_and_renderer_gradients_verified=True,optimizer_only_new_modules=True,checkpoint_roundtrip=True,real_RGB_runtime_LPIPS=True,GPU=torch.cuda.get_device_name(),source_seal=sha(R/'SOURCE_SHA256SUMS')))
        else:
            assert current==4172
            write(run/f'TRAIN_COMPLETE_rank{rank}.json',dict(passed=True,arm=a.arm,rank=rank,updates=4172,original_parameters_bitwise_unchanged=True,baseline_digest=baseline,changed_new_tensors=changed))
        dist.barrier()
        if rank==0:write(run/'COMPLETE.json',dict(status='PASSED' if a.stage=='gate' else 'COMPLETED',arm=a.arm,updates=current,world=8,training='new modules only',original_parameters_bitwise_unchanged=True,source_seal=sha(R/'SOURCE_SHA256SUMS')))
    except BaseException:
        write(run/f'FAILED_rank{rank}.json',dict(step=current,traceback=traceback.format_exc()));raise
    finally:
        if logger:logger.close()
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()
```

### source/streamid/training.py

[源码](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/training.py)；SHA256：`545c9d5dd37c7ea2b2c0e3fe3bda648a19a88891b391f8f498592ea63b668a95`。

```python
import math,time
import torch
from torch.nn import functional as F
from .evaluation_cameras import auxiliary_camera_prediction,render_cameras_from_auxiliary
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

    GT camera poses and intrinsics are NOT read by this step. Generation only
    receives batch.inputs.images. Novel RGB reaches only auxiliary positioning.
    """
    c=model.c;truth=batch['supervision'];images=batch['inputs']['images'][None]
    n=c.context_views;v=c.novel_views
    assert c.training_camera_protocol==c.evaluation_camera_protocol=='anysplat_style_existing_causal_student'
    assert c.auxiliary_training_camera_gradients
    if images.shape[1]!=n:raise ValueError('Exactly two ordered Context observations')
    weights=schedule(update_index,total_updates)
    if optimizer is not None:
        for group in optimizer.param_groups:group['lr']=weights['lr']*group.get('lr_scale',1.)
    if c.lpips_weight and perceptual is None:raise ValueError('Configured LPIPS requires verified local weights')
    tick=time.perf_counter()
    if optimizer is not None:optimizer.zero_grad(set_to_none=True)
    if images.is_cuda:torch.cuda.reset_peak_memory_stats(images.device)
    # Same Context-first causal auxiliary traversal as evaluation. Retain its
    # student camera graph for Novel RGB; no Novel task heads/GS/ID/OME updates.
    ordered_rgb=torch.cat((images[0],truth['rgb'][n:]),0)
    auxiliary_poses,auxiliary_K=auxiliary_camera_prediction(model.backbone,ordered_rgb,camera_gradients=not getattr(c,'frozen_retoken_only',False))
    del ordered_rgb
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
        cameras,render_K,gauge=render_cameras_from_auxiliary(
            geometry['c2w'][0],k[0],auxiliary_poses,auxiliary_K,list(range(n)),list(range(n,n+v)),c.image_size,c.backbone_size,camera_gradients=not getattr(c,'frozen_retoken_only',False))
        target_cameras=cameras[n:];target_k=render_K[n:]
        if torch.is_grad_enabled() and not getattr(c,'frozen_retoken_only',False):
            assert target_cameras.requires_grad and target_k.requires_grad
        del auxiliary_poses,auxiliary_K
        mask_options={'detach_geometry_for_masks':True} if c.isolate_understanding else {}
        novel=model.renderer(gs,channels,target_cameras[None],target_k[None],differentiate_intrinsics=True,**mask_options)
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
        novel_l1=(novel['rgb'].clamp(0,1)-truth['rgb'][n:][None]).abs().mean()
        for name,value in [('pose',target_cameras),('intrinsics',target_k)]:
            grad=torch.autograd.grad(novel_l1,value,retain_graph=True,allow_unused=True)[0]
            if grad is None or not torch.isfinite(grad).all() or grad.norm()<=0:
                raise RuntimeError('Novel RGB has no finite direct '+name+' gradient')
            rgb_gradient_metrics['audit/novel_RGB_'+name+'_grad_L2']=float(grad.norm())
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
    if getattr(c,'frozen_retoken_only',False) and getattr(model,'audit_frozen_gradients',False):
        params=[p for p in model.parameters() if p.requires_grad]
        if ome_metrics.get('generated_tokens',0)>0:
            terms=[('RGB',l1),('history',history_rgb_loss),('novel',(novel['rgb'].clamp(0,1)-truth['rgb'][n:][None]).abs().mean())]
            for name,term in terms:
                grads=torch.autograd.grad(term,params,retain_graph=True,allow_unused=True)
                norm=sum(float(g.detach().float().square().sum()) for g in grads if g is not None)**.5
                if not math.isfinite(norm) or norm<=0:raise RuntimeError('No frozen-decoder render gradient to retokenizer: '+name)
                rgb_gradient_metrics['audit/frozen_'+name+'_retoken_grad_L2']=norm
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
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
            'memory/num_reconstruction_tokens':scenes[-1]['num_tokens'],'memory/num_gaussians':gs.shape[1],
            'memory/num_historical_object_tokens':sum(int(row['thing_valid'].sum()) for row in diagnostic['matches']),
            'memory/kv_cache_size':model.backbone.cache_bytes(),
            'runtime/peak_gpu_memory':torch.cuda.max_memory_allocated(images.device) if images.is_cuda else 0,
            'runtime/peak_reserved_gpu_memory':torch.cuda.max_memory_reserved(images.device) if images.is_cuda else 0,
            'runtime/train_step_time':time.perf_counter()-tick,
            'camera/render_only_scale':float(gauge['scale']),
            'camera/predicted_target_RGB_camera_only':1.,
            'camera/GT_camera_used':0.,
            'camera/repeated_Context_consistent':float(gauge['repeated_Context_consistent']),
            'camera/Context_relative_pose_max_abs':gauge['Context_relative_pose_max_abs'],
            'camera/Context_K_max_abs':gauge['Context_K_max_abs'],
            'camera/auxiliary_camera_gradients':float(gauge['auxiliary_camera_gradients']),
            'camera/distillation_iterations':4.,'camera/distillation_gamma':.6}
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
    return row,dict(result=result,diagnostic=diagnostic,novel=novel,context=context,history=history,history_pairs=history_pairs,context_pairs=context_pairs,render_pairs=pairs,rgb_pairs=rgb,target_pairs=target,depth_loss=render_depth,global_context_loss=(gb,gd),novel_mask_loss=(nb,nd),novel_cameras=target_cameras,novel_intrinsics=target_k,gauge=gauge,render_cameras=cameras,render_intrinsics=render_K)
```

## 共享组件参考（90244副本）

### source/streamid/ome.py

[源码](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/ome.py)；SHA256：`ca329f5c08cd4660831a757a58631412df8625e16136f614434ded0f35f1c9d4`。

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

### source/streamid/gaussian_geometry.py

[源码](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/gaussian_geometry.py)；SHA256：`f16432b084aa693ba294176363c90bb20fb4d29e8ac0c4d8dd7681e00bc91bec`。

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

### source/streamid/reconstruction.py

[源码](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/reconstruction.py)；SHA256：`fd79d23eddaea7360c27e93133cca06fb8990d7cb9826764e9be01b731346375`。

```python
"""Per-frame geometry anchors and the existing QuerySplat decoder blocks.

B*T is a batch axis throughout: reconstruction has no temporal scene state.
Only feature content is normalized; output XYZ stays in StreamVGGT's gauge.
"""
import math
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .anchors import seed_anchors
from .spatial import SpatialInitializer
from .vendor.querysplat.enc_dec import EncDecBackbone


class Reconstruction(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d = c.reconstruction_dim
        self.layer_norms = nn.ModuleList([nn.LayerNorm(c.feature_dim) for _ in range(4)])
        self.layer_logits = nn.Parameter(torch.zeros(4))
        self.feature_adapter = nn.Sequential(nn.Linear(c.feature_dim,d), nn.GELU(), nn.LayerNorm(d))
        self.sp_initializer = SpatialInitializer(c)
        self.slot = nn.Parameter(torch.randn(c.tokens_per_frame,d)*.01)
        self.anchor_content = nn.Sequential(nn.Linear(7,d),nn.GELU(),nn.Linear(d,d))
        self.anchor_visual = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d))
        self.backbone = EncDecBackbone(SimpleNamespace(enc_embed_dim=d,
            enc_num_heads=c.reconstruction_heads, mlp_ratio=4., dec_depth=c.reconstruction_layers,
            gs_token_std=.01))
        self.geometry_head = nn.Linear(d,c.children*10)
        self.appearance_head = nn.Linear(d,c.children*13)
        patch=min(c.rgb_patch_size,c.image_size)
        self.rgb_patch=nn.Conv2d(3,d,patch,stride=patch)
        self.ray_patch=nn.Conv2d(6,d,patch,stride=patch)
        self.rgb_norm=nn.LayerNorm(d)
        self.ray_norm=nn.LayerNorm(d)
        self.color_slot=nn.Parameter(torch.zeros(c.tokens_per_frame,d))
        self.color_backbone=EncDecBackbone(SimpleNamespace(enc_embed_dim=d,
            enc_num_heads=c.reconstruction_heads,mlp_ratio=4.,dec_depth=c.color_layers,gs_token_std=.01))
        nn.init.normal_(self.geometry_head.weight,std=.002)
        nn.init.zeros_(self.geometry_head.bias)
        with torch.no_grad():
            self.geometry_head.bias.reshape(c.children,10)[:,6]=1

    def forward(self, geometry):
        c = self.c
        points = geometry['points']
        b,t,h,w,_ = points.shape
        features = sum(weight*norm(x.float()) for weight,norm,x in
            zip(self.layer_logits.softmax(0), self.layer_norms, geometry['features']))
        context = self.feature_adapter(features.flatten(0,1))
        mu,radius,color,sampled,source,structure = self.sp_initializer(geometry,context)
        center = mu.mean(1,keepdim=True)
        ell = (mu-center).square().sum(-1).mean(1,keepdim=True).sqrt().clamp_min(.05)
        content = torch.cat(((mu-center)/ell[...,None],(radius/ell)[...,None],color),-1)
        tokens = self.slot[None] + self.anchor_content(content) + self.anchor_visual(sampled) + structure
        keys,values = self.backbone._encode_to_kv(context)
        for block in self.backbone.decoder_blocks:
            if c.checkpoint_blocks and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block,tokens,keys,values,use_reentrant=False)
            else:
                tokens = block(tokens,keys,values)
        # Decode each frame exactly once; children are contiguous within parent.
        # Preserve the stable reconstruction branch's separate native RGB/ray
        # conditioning and six color decoder blocks. Object memory never enters.
        rgb=F.interpolate(geometry.get('input_rgb',geometry['rgb']).flatten(0,1),size=(c.image_size,c.image_size),
            mode='bilinear',align_corners=False,antialias=True)
        k=geometry['intrinsics'].flatten(0,1).clone()
        k[:,:2,:]*=c.image_size/h
        camera=geometry['c2w'].flatten(0,1)
        yy,xx=torch.meshgrid(torch.arange(c.image_size,device=rgb.device)+.5,
            torch.arange(c.image_size,device=rgb.device)+.5,indexing='ij')
        pixels=torch.stack((xx,yy,torch.ones_like(xx)),-1)
        directions=torch.einsum('bij,hwj->bhwi',torch.linalg.inv(k),pixels)
        directions=F.normalize(torch.einsum('bij,bhwj->bhwi',camera[:,:3,:3],directions),dim=-1)
        origins=camera[:,:3,3][:,None,None].expand_as(directions)
        plucker=torch.cat((torch.cross(origins,directions,dim=-1),directions),-1).permute(0,3,1,2)
        mean=rgb.new_tensor([.485,.456,.406])[None,:,None,None]
        std=rgb.new_tensor([.229,.224,.225])[None,:,None,None]
        rgb_context=self.rgb_norm(self.rgb_patch((rgb-mean)/std).flatten(2).transpose(1,2))
        rgb_context=rgb_context+self.ray_norm(self.ray_patch(plucker).flatten(2).transpose(1,2))
        color_keys,color_values=self.color_backbone._encode_to_kv(rgb_context)
        color=tokens+self.color_slot[None]
        for block in self.color_backbone.decoder_blocks:
            if c.checkpoint_blocks and self.training and torch.is_grad_enabled():
                color=checkpoint(block,color,color_keys,color_values,use_reentrant=False)
            else:color=block(color,color_keys,color_values)
        gaussians=self.decode_tokens(tokens,color,mu,radius)
        return dict(object_superpoint_clouds=self.sp_initializer.last_clouds,
            tokens=tokens.reshape(b,t,c.tokens_per_frame,-1),
            color_tokens=color.reshape(b,t,c.tokens_per_frame,-1),
            gaussians=gaussians.reshape(b,t,c.tokens_per_frame*c.children,-1),
            anchors=mu.reshape(b,t,c.tokens_per_frame,3),
            anchor_radii=radius.reshape(b,t,c.tokens_per_frame),
            anchor_source=source.reshape(b,t,c.tokens_per_frame))

    def decode_tokens(self,tokens,color,mu,radius):
        c=self.c;b,n,_=tokens.shape
        raw=self.geometry_head(tokens).reshape(b,n,c.children,10).float()
        post = self.appearance_head(color).reshape(b,n,c.children,13).float()
        xyz = mu[:,:,None] + radius[:,:,None,None]*raw[...,:3]
        scale_cap = c.scale_cap
        scale = (raw[...,3:6]-(1-math.log(scale_cap))).clamp(max=math.log(scale_cap)).exp()
        quaternion = raw[...,6:10]
        identity = torch.zeros_like(quaternion); identity[...,0]=1
        quaternion = torch.where(quaternion.norm(dim=-1,keepdim=True)>1e-8,
            F.normalize(quaternion,dim=-1,eps=1e-8),identity)
        dc = .5*post[...,:3].tanh()/.28209479177387814
        rest = c.sh_rest_scale*post[...,3:12].tanh()
        alpha = (post[...,12:13]-2).sigmoid()
        gaussians = torch.cat((xyz,alpha,scale,quaternion,dc,rest),-1).flatten(1,2)
        return gaussians
```

### source/streamid/rendering.py

[源码](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/rendering.py)；SHA256：`6b6487ed0fa7c55abc4ac0165384f18daeccf4f11727bb474a659146f425c185`。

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
        from .camera_rgb_renderer import camera_gradient_renderer
        self.camera_gradient_native=camera_gradient_renderer(self.native)
    def __call__(self,gs,features,c2w,k,detach_geometry_for_masks=False,differentiate_intrinsics=False):
        view=torch.linalg.inv(c2w).transpose(-1,-2)
        intr=torch.stack((k[...,0,0],k[...,1,1],k[...,0,2],k[...,1,2]),-1)
        with torch.autocast(gs.device.type,enabled=False):
            rgb_renderer=self.camera_gradient_native if differentiate_intrinsics else self.native
            rgb=rgb_renderer.render(gs.float(),view.float(),gs.new_zeros(3),intr.float())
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

### source/streamid/explicit_runtime.py

[源码](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/explicit_runtime.py)；SHA256：`287ac3f9665368640ae4b9106bf56c6fd2ee15cc2636ecb9619f31df639eb94d`。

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

