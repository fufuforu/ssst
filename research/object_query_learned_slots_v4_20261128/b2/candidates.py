"""A2 capped sqrt-count allocation, unique single-frame geometry, A2 query pooling."""
import torch
from torch import nn
from torch.nn import functional as F


class CandidateInitializer(nn.Module):
    def __init__(self,c,initializer,anchor_visual):
        super().__init__();self.c=c;self.initializer=initializer;self.anchor_visual=anchor_visual
        self.to_latent=nn.Sequential(nn.LayerNorm(c.decoder_dim),nn.Linear(c.decoder_dim,c.dim))
        self.appearance=nn.Linear(c.dim+3,c.semantic_dim)

    def forward(self,image,encoded,frame,points,depth):
        from tokengs.models.unified_superpoints import lift_context_cloud
        from streaming_v1.state import SpatialState
        from scipy.spatial import cKDTree
        c=self.c;h,w=image.shape[-2:]
        omega=dict(points=points[:,None],depth=depth[:,None],confidence=encoded['confidence'][:,None],
                   patch_layers=encoded['taps'])
        seed=dict(rgb=image[:,None],omega=omega)
        features=encoded['semantic_features'][:,None]
        proposals=[[dict(mask=m) for m in encoded['masks']]]
        cfg=self.initializer.pool.config
        cloud=lift_context_cloud(omega,features,image[:,None],cfg,proposals)
        # Adapt only the single-frame sampling density. Original point_grid48
        # cannot provide 4096 distinct single-frame sites. No repeated anchors.
        if len(cloud['points'])<c.tokens_per_frame:
            from tokengs.models.unified_superpoints import esam_image_partition,scene_frame
            xyz=points[0].reshape(-1,3).detach()
            valid=torch.isfinite(xyz).all(-1)&(depth.flatten()>0)
            source=valid.nonzero().flatten()
            _,inverse=torch.unique(xyz[source],dim=0,return_inverse=True)
            first=torch.full((int(inverse.max())+1,),len(source),device=image.device,dtype=torch.long)
            first.scatter_reduce_(0,inverse,torch.arange(len(source),device=image.device),reduce='amin')
            source=source[first]
            if len(source)<c.tokens_per_frame:
                raise ValueError(f'Only {len(source)} distinct valid points; cannot initialize {c.tokens_per_frame} without duplication')
            # Preserve dense unique support if voxel fusion became too coarse.
            if len(source)>c.max_points:
                source=source[torch.linspace(0,len(source)-1,c.max_points,device=image.device).long()]
            labels=esam_image_partition(proposals[0],h,w,image.device).flatten()[source]
            _,labels=labels.unique(sorted=True,return_inverse=True)
            origin,scale=scene_frame(xyz[source]);count=len(source)
            cloud=dict(points=xyz[source],source_indices=source,source_to_point=torch.arange(count,device=image.device),
                       point_superpoint_ids=labels,scale=scale,origin=origin)
        result=self.initializer(cloud,seed)
        ids=result['indices'][0]
        if ids.unique().numel()!=c.tokens_per_frame or result['plan']['indices'].unique().numel()!=c.tokens_per_frame:
            raise ValueError('A2 allocator repeated a candidate anchor')
        centers=result['mu']*.25;radius=result['radius'][...,None]*.25
        # The A2 allocator deliberately selects geometry under no_grad. Keep
        # that discrete plan, but differentiate the actual fused point averages
        # at the selected indices into current depth and camera predictions.
        from tokengs.models.unified_superpoints import scatter_mean
        live_sources=points.reshape(-1,3)[cloud['source_indices']]
        live_points=scatter_mean(live_sources,cloud['source_to_point'],len(cloud['points']))
        live_centers=live_points[result['plan']['indices']][None]
        centers=centers.detach()+live_centers-live_centers.detach()
        # Replace SpatialInitializer's dense anchor-radius matrix with tree KNN
        # in the factory. Same sixth-neighbor definition, bounded allocation.
        visual=self.anchor_visual(result['visual'])+self.initializer.projection(result['sp_query'])
        latent=self.to_latent(visual)
        side=int(frame.shape[1]**.5)
        pixels=torch.stack(((ids%w+.5)*2/w-1,(ids//w+.5)*2/h-1),-1)
        sampled=F.grid_sample(frame.transpose(1,2).reshape(1,c.dim,side,side),pixels[None,None],align_corners=False)
        latent=latent+sampled[:,:,0].transpose(1,2)
        color=result['color'];appearance=self.appearance(torch.cat((latent,color),-1))
        return SpatialState(latent,torch.arange(c.tokens_per_frame,device=image.device)[None],centers,radius,
                            appearance,torch.ones(1,c.tokens_per_frame,device=image.device,dtype=torch.bool),
                            torch.zeros(1,c.tokens_per_frame,device=image.device,dtype=torch.long)),ids
