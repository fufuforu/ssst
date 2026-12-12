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
