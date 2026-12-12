"""2048-D queries read frozen StreamVGGT patch features through trained adapters."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .a2_superpoints import UnifiedQueryConfig,SuperpointQueryInitializer,scatter_mean
from .persistent_state import blend_incremental_membership, one_to_one_state_matches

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

    def forward(self,geometry,anchor_source,clouds,persistent_state=None,identity=None,state_prior=None):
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
            support=self.last_query_support[0]
            dynamic_count=counts[0]
            persistent_ids=()
            persistent_queries=q.new_empty((0,c.object_dim))
            persistent_centers=q.new_empty((0,3))
            state_spatial=q.new_empty((0,c.object_dim))
            state_reliability=q.new_empty((0,))
            state_observation=q.new_empty((0,))
            state_matches={}
            prior_sp=None
            if persistent_state is not None:
                persistent_ids,persistent_queries,persistent_centers=persistent_state.memory.ordered(q.device)
                if persistent_ids:
                    state_reliability=q.new_zeros(len(persistent_ids))
                    state_observation=q.new_zeros(len(persistent_ids))
                    state_spatial=q.new_zeros((len(persistent_ids),c.object_dim))
                    overlaps=q.new_zeros((dynamic_count,len(persistent_ids)))
                    if state_prior is not None and tuple(state_prior['ids'])==tuple(persistent_ids):
                        pixels=support['source_indices'].long()
                        groups=support['source_superpoint_ids'].long()
                        prior_sp=q.new_zeros((len(persistent_ids),dynamic_count))
                        soft=state_prior['soft'].flatten(1)
                        reliability=state_prior['reliability'].flatten()
                        for spid in range(dynamic_count):
                            select=groups==spid
                            if select.any():
                                source=pixels[select]
                                prior_sp[:,spid]=soft[:,source].mean(-1)
                        overlaps=prior_sp.T
                        gh,gw=geometry['grid']
                        rel_grid=F.interpolate(state_prior['reliability'][None,None].float(),size=(gh,gw),mode='bilinear',align_corners=False)[0,0].flatten()
                        features=memory[j].float()
                        for si in range(len(persistent_ids)):
                            weights=F.interpolate(state_prior['soft'][si:si+1,None].float(),size=(gh,gw),mode='bilinear',align_corners=False)[0,0].flatten()
                            state_spatial[si]=(weights[:,None]*features).sum(0)/weights.sum().clamp_min(1e-6)
                            state_reliability[si]=(weights*rel_grid).sum()/weights.sum().clamp_min(1e-6)
                        source=anchor_source[0,j].long()
                        prior_anchor=state_prior['masks'].flatten(1)[:,source]
                        reliability_anchor=(state_prior['reliability'].flatten()[source][None]
                                            *prior_anchor).clamp(0,1)
                    else:
                        prior_anchor=None;reliability_anchor=None
                    if identity is not None:
                        words=torch.tensor(persistent_ids,device=q.device,dtype=torch.long)
                        assoc=identity.associate(q[0,:dynamic_count].float(),persistent_queries.float(),words)
                        scores=assoc['cos'].detach().float()
                        accepted=assoc['p_new'].detach()[:,None] <= identity.threshold
                        if persistent_state.variant in ('P2','P3') and state_prior is not None and tuple(state_prior['ids'])==tuple(persistent_ids):
                            accepted |= ((overlaps>=.20)&(state_reliability[None]>=.15))
                            scores=scores+.75*overlaps
                        state_matches=one_to_one_state_matches(scores,accepted)
                        for spid,stateid in state_matches.items():
                            state_observation[stateid]=assoc['old_prob'][spid].max().detach()
                    else:
                        state_matches={}
                    dynamic_q=q[:,:dynamic_count]
                    stuff_q=q[:,dynamic_count:]
                    dynamic_pos=pos[:,:dynamic_count]
                    stuff_pos=pos[:,dynamic_count:]
                    if persistent_state.variant in ('P2','P3'):
                        origin=clouds[j]['origin'];scale=clouds[j]['scale'].clamp_min(1e-6)
                        coords=torch.cat(((persistent_centers-origin)/scale,torch.zeros((len(persistent_ids),1),device=q.device)), -1)
                        state_pos=self.sp_to_pos(coords[None].detach())
                    else:
                        state_pos=torch.zeros((1,len(persistent_ids),c.object_dim),device=q.device,dtype=q.dtype)
                    q=torch.cat((persistent_queries[None].to(q.dtype),dynamic_q,stuff_q),1)
                    pos=torch.cat((state_pos.to(pos.dtype),dynamic_pos,stuff_pos),1)
                    query_indices=torch.arange(dynamic_count,device=q.device,dtype=torch.long)+len(persistent_ids)
                    for spid,stateid in state_matches.items():query_indices[spid]=stateid
                    state_current_centers=persistent_centers.clone()
                    for spid,stateid in state_matches.items():
                        state_current_centers[stateid]=self.last_centers[spid]
                    support=dict(support,persistent_ids=tuple(persistent_ids),
                        persistent_query_indices=tuple(range(len(persistent_ids))),
                        persistent_centers=persistent_centers.detach(),
                        query_centers=torch.cat((state_current_centers,self.last_centers)).detach(),
                        query_indices=query_indices,
                        state_matches=tuple(sorted(state_matches.items())),
                        stuff_indices=(len(persistent_ids)+dynamic_count,len(persistent_ids)+dynamic_count+1))
                    self.last_query_support[0]=support
                else:
                    support=dict(support,persistent_ids=(),persistent_query_indices=(),
                        query_centers=self.last_centers.detach(),
                        query_indices=torch.arange(dynamic_count,device=q.device,dtype=torch.long))
                    self.last_query_support[0]=support
            else:
                prior_anchor=None;reliability_anchor=None
                support=dict(support,persistent_ids=(),persistent_query_indices=(),
                    query_centers=self.last_centers.detach(),
                    query_indices=torch.arange(dynamic_count,device=q.device,dtype=torch.long))
                self.last_query_support[0]=support
            if getattr(self,'history_guidance',None):
                q,pos,support=self.history_guidance.generate_queries(q,pos,self.last_query_support[0],anchor_source[0,j],memory[j:j+1],clouds[j])
                self.last_query_support[0]=support
            self.last_query_counts.extend(counts);supports.append(self.last_query_support[0]);mem=memory[j:j+1]
            for layer in self.layers:
                if c.checkpoint_blocks and self.training and torch.is_grad_enabled():q=checkpoint(layer,q,mem,pos,use_reentrant=False)
                else:q=layer(q,mem,pos)
            if persistent_state is not None and len(persistent_ids):
                decoded=q[0,:len(persistent_ids)]
                updated=persistent_state(persistent_queries,decoded,state_spatial,
                    state_observation,state_reliability)
                q=torch.cat((updated[None].to(q.dtype),q[:,len(persistent_ids):]),1)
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
            if persistent_state is not None and persistent_ids:
                for state_index,object_id in enumerate(persistent_ids):
                    previous_class=persistent_state.memory.states[object_id].class_probs.to(classes.device)
                    classes[0,state_index,2:20]=(.5*classes[0,state_index,2:20]
                        +.5*previous_class[2:20].clamp_min(1e-6).log())
            ns=counts[0]+len(persistent_ids)
            fixed=classes.new_full((1,2,21),-1e4);fixed[0,0,0]=0;fixed[0,1,1]=0
            classes=torch.cat((classes[:,:ns],fixed,classes[:,ns+2:]),1)
            mass=logits.sigmoid()
            if persistent_state is not None and persistent_state.variant=='P3' and prior_anchor is not None:
                before=mass[0].detach()
                mass=blend_incremental_membership(mass[0],tuple(range(len(persistent_ids))),prior_anchor,reliability_anchor)[None].to(logits.dtype)
                support['membership_changed_anchor_fraction']=float(((mass[0]-before).abs().amax(-1)>1e-4).float().mean())
                support['membership_mean_abs_delta']=float((mass[0]-before).abs().mean())
            if persistent_state is not None:
                support['projected_state_count']=len(persistent_ids)
                support['projected_visible_state_count']=int(state_reliability.ge(.15).sum()) if len(state_reliability) else 0
                support['state_match_count']=len(state_matches)
                support['state_observation_confidence_mean']=float(state_observation.mean()) if len(state_observation) else 0.
            frames.append((q,classes,logits,mass))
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
