# SPDX-License-Identifier: Apache-2.0
import math
import torch
from torch import nn
from torch.nn import functional as F
from .config import Config
from .state import SpatialState,SemanticState,ObjectState,CameraState,SceneState,unbatch_states
from .layers import RecurrentBlock,AllAdmission,rotation_6d,run_block
from .decoder import FullSceneDecoder
from .objects import PersistentUnderstanding


class StreamingTokenScene3D(nn.Module):
    """Single production recurrent core. No hidden RGB/KV/GS cache and no hooks.

    Encoder returns current-frame features/depth/semantics/proposals only;
    renderer supplies RGB/depth/feature splatting and its semantic adjoint.
    State is an explicit argument; step and forward_sequence share all code.
    """
    def __init__(self,encoder,renderer,config=None):
        super().__init__();self.c=c=config or Config();self.encoder=encoder;self.renderer=renderer
        d=c.recurrent_dim;s=c.semantic_dim
        self.visual=nn.Sequential(nn.LayerNorm(c.visual_dim),nn.Linear(c.visual_dim,d))
        self.intrinsic=nn.Linear(4,d);self.frame_position=nn.Linear(2,d)
        self.recurrent=nn.ModuleList([RecurrentBlock(d,c.heads) for _ in range(c.recurrent_blocks)])
        self.camera_query=nn.Parameter(torch.randn(1,1,d)*.02)
        self.camera_head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,9))
        nn.init.zeros_(self.camera_head[-1].weight)
        with torch.no_grad():self.camera_head[-1].bias.copy_(torch.tensor([1.,0.,0.,0.,1.,0.,0.,0.,0.]))
        self.depth_adapter=nn.Linear(d,1);nn.init.zeros_(self.depth_adapter.weight);nn.init.zeros_(self.depth_adapter.bias)
        self.anchor_update=nn.Linear(d,4);nn.init.zeros_(self.anchor_update.weight);nn.init.zeros_(self.anchor_update.bias)
        self.candidate=nn.Sequential(nn.Linear(d+7,d),nn.GELU(),nn.Linear(d,d))
        self.appearance=nn.Linear(d+3,s);self.appearance_update=nn.GRUCell(s,s)
        self.admission=AllAdmission();self.decoder=FullSceneDecoder(c)
        self.understanding=PersistentUnderstanding(c)
        self.initial_object=nn.Parameter(torch.randn(1,c.max_object_queries,s)*.02)
        self.parameter_sources={}

    def init_state(self,device=None):
        c=self.c;device=device or next(self.parameters()).device
        def z(*shape):return torch.zeros(*shape,device=device)
        empty=z(1,0,c.recurrent_dim);boolean=torch.zeros(1,0,device=device,dtype=torch.bool)
        spatial=SpatialState(empty,torch.empty(1,0,device=device,dtype=torch.long),z(1,0,3),z(1,0,1),
            z(1,0,c.semantic_dim),boolean,torch.empty(1,0,device=device,dtype=torch.long))
        semantic=SemanticState(z(1,0,c.semantic_dim),z(1,0,1),boolean.clone())
        objects=ObjectState(self.initial_object.to(device),torch.full((1,c.max_object_queries),-1,device=device,dtype=torch.long),
            z(1,c.max_object_queries,c.identity_dim),z(1,c.max_object_queries),
            torch.zeros(1,c.max_object_queries,device=device,dtype=torch.bool),z(1,c.max_object_queries,3),
            z(1,c.max_object_queries,3)+.1)
        return SceneState(spatial,semantic,objects,CameraState(torch.eye(4,device=device)[None],z(1,1)+1,
            torch.zeros(1,device=device,dtype=torch.long)))

    def step(self,image,intrinsics,state=None):
        if image.ndim!=4 or image.shape[1]!=3 or intrinsics.shape!=(image.shape[0],4):
            raise ValueError('step accepts current RGB [B,3,H,W] and K [B,4] only')
        if not torch.isfinite(image).all() or image.min()<0 or image.max()>1:raise ValueError('Invalid RGB')
        if not torch.isfinite(intrinsics).all() or (intrinsics[:,:2]<=0).any():raise ValueError('Invalid K')
        if image.shape[0]!=1:
            if state is None:states=[self.init_state(image.device) for _ in image]
            elif isinstance(state,list):states=state
            else:states=unbatch_states(state)
            if len(states)!=len(image):raise ValueError('Batch/state length mismatch')
            pairs=[self.step(image[b:b+1],intrinsics[b:b+1],states[b]) for b in range(len(image))]
            return [p[0] for p in pairs],[p[1] for p in pairs]
        state=state or self.init_state(image.device)
        if not state.spatial.valid_mask.all():
            state=unbatch_states(state)[0] # Never decode padded tokens.
        c=self.c;old=state.spatial;m=old.latent_tokens.shape[1];h,w=image.shape[-2:]
        with torch.profiler.record_function('single_frame_encoder'):
            encoded=self.encoder(image,intrinsics) # Exactly one current-frame invocation.
        frame=self.visual(encoded['features'])
        p=frame.shape[1];side=math.isqrt(p)
        if side*side!=p:raise ValueError('Square patch grid required')
        y,x=torch.meshgrid(torch.linspace(-1,1,side,device=image.device),torch.linspace(-1,1,side,device=image.device),indexing='ij')
        frame=frame+self.frame_position(torch.stack((x,y),-1).reshape(1,p,2))+self.intrinsic(intrinsics/w)[:,None]
        frame=torch.cat((self.camera_query.expand(1,-1,-1),frame),1)
        scene=old.latent_tokens
        with torch.profiler.record_function('recurrent_frame_scene'):
            for block in self.recurrent:
                frame,scene=run_block(block,(frame,scene,old.anchor_centers,old.anchor_radii),c.checkpoint_blocks)
        raw_camera=self.camera_head(frame[:,0]).float()
        rotation=rotation_6d(raw_camera[:,:6]);translation=raw_camera[:,6:]*c.units_per_meter
        camera=torch.cat((torch.cat((rotation,translation[:,:,None]),-1),image.new_tensor([0.,0.,0.,1.])[None,None]),1)
        first=(state.camera.frame_index==0)[:,None,None]
        camera=torch.where(first,torch.eye(4,device=image.device)[None],camera)
        # Metric single-frame prior plus recurrent scene-conditioned depth correction.
        correction=self.depth_adapter(frame[:,1:]).reshape(1,1,side,side).float().clamp(-2,2)
        correction=F.interpolate(correction,size=(h,w),mode='bilinear',align_corners=False)
        depth=encoded['depth'].float()*correction.exp()
        yy,xx=torch.meshgrid(torch.arange(h,device=image.device)+.5,torch.arange(w,device=image.device)+.5,indexing='ij')
        xy=(torch.stack((xx,yy),-1)[None]-intrinsics[:,None,None,2:])/intrinsics[:,None,None,:2]
        points=torch.cat((xy,torch.ones_like(xy[...,:1])),-1)*depth[:,0,:,:,None]
        # Apply the actual first-frame gauge also to unprojection, not raw pose.
        pointmap=torch.einsum('bij,bhwj->bhwi',camera[:,:3,:3],points)+camera[:,None,None,:3,3]
        xyzgrid=F.interpolate(pointmap.permute(0,3,1,2),size=(side,side),mode='bilinear',align_corners=False).flatten(2).transpose(1,2)
        colors=F.interpolate(image,size=(side,side),mode='bilinear',align_corners=False).flatten(2).transpose(1,2)
        valid=torch.isfinite(xyzgrid).all(-1)&torch.isfinite(frame[:,1:]).all(-1)
        # Deterministic, no confidence/novelty filtering. Unique finite patch sites
        # are sampled in raster order; no fabricated duplicate/padding anchors.
        available=valid[0].nonzero().flatten()
        if not len(available):raise ValueError('No valid current candidates')
        take=min(c.tokens_per_frame,len(available))
        ix=available[torch.linspace(0,len(available)-1,take,device=image.device).long()]
        xyz=xyzgrid[:,ix];feat=frame[:,1:][:,ix];color=colors[:,ix]
        with torch.no_grad():
            distance=torch.cdist(xyz.float(),xyz.float())[0]
            distance.fill_diagonal_(float('inf'))
            radius=(distance.topk(min(6,max(1,take-1)),largest=False).values[:,-1] if take>1
                    else xyz.new_full((1,),.05))
            radius=radius.clamp(.001,.5)[None,:,None]
        candidate=self.candidate(torch.cat((feat,xyz,radius,color),-1))
        appearance=self.appearance(torch.cat((feat,color),-1))
        source=ix[None]
        candidate,xyz,radius,appearance,source=self.admission(candidate,xyz,radius,appearance,source,m,c.max_spatial_tokens)
        new=candidate.shape[1]
        delta=self.anchor_update(scene).float()
        centers=old.anchor_centers+old.anchor_radii*delta[...,:3].tanh()*.1
        radii=old.anchor_radii*delta[...,3:].clamp(-.2,.2).exp()
        # Appearance memory reads current frame via scene's recurrent update.
        if m:
            new_app=self.appearance(torch.cat((scene,scene.new_zeros(1,m,3)),-1))
            old_app=self.appearance_update(new_app.flatten(0,1),old.appearance_features.flatten(0,1)).reshape(1,m,-1)
        else:old_app=old.appearance_features
        token_ids=torch.cat((old.token_ids,torch.arange(m,m+new,device=image.device)[None]),1)
        spatial=SpatialState(torch.cat((scene,candidate),1),token_ids,torch.cat((centers,xyz),1),
            torch.cat((radii,radius),1),torch.cat((old_app,appearance),1),
            torch.ones(1,m+new,device=image.device,dtype=torch.bool),
            torch.cat((old.creation_step,state.camera.frame_index[:,None].expand(-1,new)),1))
        with torch.profiler.record_function('full_scene_gaussian_decode'):
            gs,decoded=self.decoder(spatial,frame[:,1:])
        # Full-scene output is newly decoded; neither gs nor images enter state.
        with torch.profiler.record_function('renderer_weighted_semantic_memory'):
            semantics=self.understanding.update_semantics(state.semantic,new,gs,decoded,
                encoded['semantic_features'],camera,intrinsics,self.renderer)
        with torch.profiler.record_function('objects_association_birth_membership'):
            objects,under=self.understanding(state.objects,semantics,gs,decoded,spatial,
                encoded['semantic_features'],camera,intrinsics,encoded['masks'],pointmap)
        next_state=SceneState(spatial,semantics,objects,CameraState(camera,state.camera.scene_scale,
            state.camera.frame_index+1))
        prediction=dict(gaussians=gs,**under,c2w=camera,depth=depth,pointmap=pointmap,
            parent_token_ids=token_ids.repeat_interleave(16,1),
            child_indices=torch.arange(16,device=image.device).repeat(m+new)[None],
            candidate_source_indices=source,candidate_masks=encoded['masks'],
            raw_camera=raw_camera,num_new_tokens=new,num_tokens=m+new,
            invalid_candidate_count=c.tokens_per_frame-take,capacity_full=m+new>=c.max_spatial_tokens,
            current_shape=(h,w),frame_index=int(state.camera.frame_index[0]))
        return prediction,next_state

    def forward_sequence(self,images,intrinsics,state=None,detach_every=None):
        if images.ndim!=5 or intrinsics.shape!=images.shape[:2]+(4,):raise ValueError('Sequence RGB/K shapes')
        outputs=[]
        for step in range(images.shape[1]):
            out,state=self.step(images[:,step],intrinsics[:,step],state)
            outputs.append(out)
            if detach_every and (step+1)%detach_every==0:
                state=state.detach() if isinstance(state,SceneState) else [s.detach() for s in state]
        return outputs,state

    def forward(self,images,intrinsics):return self.forward_sequence(images,intrinsics)

    def render(self,pred,c2w,intrinsics):
        return self.renderer.render_scene(pred,c2w,intrinsics)
