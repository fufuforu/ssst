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
