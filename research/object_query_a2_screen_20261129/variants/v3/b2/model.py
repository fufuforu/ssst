import torch
from torch import nn
from torch.nn import functional as F
from streaming_v1.layers import RecurrentBlock, run_block, rotation_6d
from streaming_v1.state import SpatialState, SemanticState
from .state import State,select_spatial,concatenate
from .objects import Understanding
from .admission import ObjectGuidedAdmission


def empty_semantic(device,dim):
    return SemanticState(torch.zeros(1,0,dim,device=device),torch.zeros(1,0,1,device=device),
                         torch.zeros(1,0,device=device,dtype=torch.bool))


class Model(nn.Module):
    def __init__(self,c,encoder,renderer,initializer,decoder):
        super().__init__();self.c=c;self.encoder=encoder;self.renderer=renderer
        self.initializer=initializer;self.decoder=decoder
        self.visual=nn.Sequential(nn.LayerNorm(c.visual_dim),nn.Linear(c.visual_dim,c.dim))
        self.position=nn.Linear(2,c.dim);self.intrinsic=nn.Linear(4,c.dim)
        self.camera_query=nn.Parameter(torch.randn(1,1,c.dim)*.02)
        self.recurrent=nn.ModuleList([RecurrentBlock(c.dim,c.heads) for _ in range(c.recurrent_blocks)])
        self.camera_head=nn.Sequential(nn.LayerNorm(c.dim),nn.Linear(c.dim,9))
        nn.init.zeros_(self.camera_head[-1].weight)
        with torch.no_grad():self.camera_head[-1].bias.copy_(torch.tensor([1.,0.,0.,0.,1.,0.,0.,0.,0.]))
        self.depth_adapter=nn.Linear(c.dim,1);nn.init.zeros_(self.depth_adapter.weight);nn.init.zeros_(self.depth_adapter.bias)
        self.anchor_update=nn.Linear(c.dim,4);nn.init.zeros_(self.anchor_update.weight);nn.init.zeros_(self.anchor_update.bias)
        self.appearance_update=nn.GRUCell(c.semantic_dim,c.semantic_dim)
        self.appearance_input=nn.Linear(c.dim,c.semantic_dim)
        self.understanding=Understanding(c)
        self.admission=ObjectGuidedAdmission(c.admission)

    def render(self,pred,camera,k,panoptic=True):
        if not panoptic and hasattr(self.renderer,'render_loss_view'):
            return self.renderer.render_loss_view(pred,camera,k)
        return self.renderer.render_scene(pred,camera,k)

    def contribution(self,gs,camera,k):
        with torch.no_grad():
            if hasattr(self.renderer,'contribution_mass'):
                return self.renderer.contribution_mass(gs.detach(),camera.detach(),k.detach())
            ones=gs.new_ones(1,1,self.c.image_size,self.c.image_size)
            _,mass=self.renderer.lift(ones,gs.detach(),camera.detach(),k.detach())
        return mass

    def geometry_objects(self,objects,pred,mass):
        from streaming_v1.state import ObjectState
        n=objects.object_queries.shape[1]
        weight=pred['membership'][0,:,:n].detach()*mass.flatten()[:,None]
        norm=weight.sum(0)
        weight=weight/norm.clamp_min(1e-8)[None]
        xyz=pred['gaussians'][0,:,:3].detach()
        centers=weight.T@xyz
        variance=torch.einsum('gq,gqd->qd',weight,(xyz[:,None]-centers[None]).square())
        visible=norm>self.c.object_visibility_mass
        return ObjectState(objects.object_queries,objects.object_ids,objects.identity_embeddings,
                           objects.object_confidence,objects.active_mask,
                           torch.where(visible[None,:,None],centers[None],objects.centers),
                           torch.where(visible[None,:,None],(variance+.000025).sqrt()[None],objects.scales))

    def step(self,image,k,state=None,update=0):
        c=self.c
        if image.shape!=(1,3,c.image_size,c.image_size) or k.shape!=(1,4):
            raise ValueError('B2 step accepts current RGB and K only, single scene per rank')
        encoded=self.encoder(image,k)
        frame=self.visual(encoded['features']);side=int(frame.shape[1]**.5)
        yy,xx=torch.meshgrid(torch.linspace(-1,1,side,device=image.device),torch.linspace(-1,1,side,device=image.device),indexing='ij')
        frame=frame+self.position(torch.stack((xx,yy),-1).reshape(1,-1,2))+self.intrinsic(k/c.image_size)[:,None]
        frame=torch.cat((self.camera_query,frame),1)
        if state is None:
            scene=frame.new_empty(1,0,c.dim);xyz=frame.new_empty(1,0,3);radii=frame.new_empty(1,0,1)
        else:
            scene=state.spatial.latent_tokens;xyz=state.spatial.anchor_centers;radii=state.spatial.anchor_radii
        for block in self.recurrent:
            frame,scene=run_block(block,(frame,scene,xyz,radii),c.checkpoint_blocks)
        raw=self.camera_head(frame[:,0]).float()
        camera=torch.cat((torch.cat((rotation_6d(raw[:,:6]),(raw[:,6:]*c.units_per_meter)[:,:,None]),-1),
                          image.new_tensor([0.,0.,0.,1.])[None,None]),1)
        if state is None:camera=torch.eye(4,device=image.device)[None]
        correction=self.depth_adapter(frame[:,1:]).reshape(1,1,side,side).float().clamp(-2,2)
        depth=encoded['depth'].float()*F.interpolate(correction,size=image.shape[-2:],mode='bilinear',align_corners=False).exp()
        y,x=torch.meshgrid(torch.arange(c.image_size,device=image.device)+.5,torch.arange(c.image_size,device=image.device)+.5,indexing='ij')
        xy=(torch.stack((x,y),-1)[None]-k[:,None,None,2:])/k[:,None,None,:2]
        local=torch.cat((xy,torch.ones_like(xy[...,:1])),-1)*depth[:,0,:,:,None]
        points=torch.einsum('bij,bhwj->bhwi',camera[:,:3,:3],local)+camera[:,None,None,:3,3]
        candidate,source=self.initializer(image,encoded,frame[:,1:],points,depth)
        step=0 if state is None else state.step
        candidate.creation_step[:]=step
        cgs,cdecoded=self.decoder(candidate,frame[:,1:])
        csem=self.understanding.update_semantics(empty_semantic(image.device,c.semantic_dim),c.tokens_per_frame,
                     cgs,cdecoded,encoded['semantic_features'],camera,k,self.renderer)
        cobjects,mask_indices=self.understanding.candidate_objects(csem,cdecoded,encoded['semantic_features'],encoded['masks'],points,encoded.get('mask_scores'))
        cmass=self.contribution(cgs,camera,k)
        history=None;hgs=None;hmass=None;hspatial=None
        if state is not None:
            delta=self.anchor_update(scene).float()
            centers=xyz+radii*delta[...,:3].tanh()*.1
            radius=radii*delta[...,3:].clamp(-.2,.2).exp()
            app=self.appearance_update(self.appearance_input(scene).flatten(0,1),state.spatial.appearance_features.flatten(0,1)).reshape(1,-1,c.semantic_dim)
            hspatial=SpatialState(scene,state.spatial.token_ids,centers,radius,app,state.spatial.valid_mask,state.spatial.creation_step)
            # Historical decode serves only detached rule admission/visibility
            # and no-grad diagnostics. The live hspatial is decoded again for
            # full-scene supervision below; retain that complete BPTT path.
            with torch.no_grad():
                hgs,hdecoded=self.decoder(hspatial,frame[:,1:])
            hmass=self.contribution(hgs,camera,k)
            old_objects=state.objects
        else:old_objects=self.understanding.empty_objects(image.device)
        scene_evidence=[self.understanding.evidence(csem,cdecoded,candidate)]
        if state is not None:
            scene_evidence.append(self.understanding.evidence(state.semantic,hdecoded,hspatial))
        objects,proposals,propagation=self.understanding.propagate(old_objects,cobjects,
            encoded['semantic_features'],scene_evidence,camera,k)
        solo=self.understanding.associate(proposals,csem,cgs,cdecoded,candidate)
        solo.update(c2w=camera,intrinsics=k,depth=depth,mask_indices=mask_indices)
        candidate_scene=self.understanding.associate(objects,csem,cgs,cdecoded,candidate)
        if state is not None:
            with torch.no_grad():
                history=self.understanding.associate(objects,state.semantic,hgs,hdecoded,hspatial)
        keep,diagnostics=self.admission(cgs,hgs,candidate_scene['membership'],
            None if history is None else history['membership'],propagation['object_kinds'],cmass,c.children,update)
        accepted=keep.nonzero().flatten()
        new_ids=torch.arange(0 if state is None else state.next_token_id,
                             (0 if state is None else state.next_token_id)+c.tokens_per_frame,device=image.device)
        if state is None:
            spatial=candidate;semantic=csem;gs=cgs;decoded=cdecoded;parents=new_ids[None]
        else:
            spatial=concatenate(hspatial,select_spatial(candidate,accepted))
            parents=torch.cat((state.parent_ids,new_ids[accepted][None]),1)
            # Re-decode the unified scene. Old/candidate GS remain transient loss
            # outputs, never stored as the next persistent state.
            gs,decoded=self.decoder(spatial,frame[:,1:])
            semantic=self.understanding.update_semantics(state.semantic,len(accepted),gs,decoded,
                              encoded['semantic_features'],camera,k,self.renderer)
        full=self.understanding.associate(objects,semantic,gs,decoded,spatial)
        full.update(c2w=camera,intrinsics=k,depth=depth,parent_token_ids=parents.repeat_interleave(c.children,1),
                    child_indices=torch.arange(c.children,device=image.device).repeat(spatial.latent_tokens.shape[1])[None])
        if gs.shape[1]!=spatial.latent_tokens.shape[1]*c.children:
            raise RuntimeError('Dynamic scene Gaussian/parent count mismatch')
        next_state=State(spatial,semantic,objects,camera,step+1,int(new_ids[-1])+1,parents,full['membership'])
        output=dict(full=full,solo=solo,history=history,candidate_spatial=candidate,
                    source_masks=encoded['masks'],
                    previous_objects=old_objects,candidate_objects=proposals,propagation=propagation,
                    accepted=keep,admission=diagnostics,candidate_source_indices=source,
                    num_tokens=spatial.latent_tokens.shape[1],num_gaussians=gs.shape[1],
                    candidate_mass=cmass,history_mass=hmass,step=step)
        return output,next_state

    def forward(self,images,intrinsics,update=0):
        state=None;outputs=[]
        for t in range(images.shape[1]):
            out,state=self.step(images[:,t],intrinsics[:,t],state,update)
            outputs.append(out)
        return outputs,state
