"""Observation decoder + supervised persistent readout, RGB predictions only."""
import math
import torch
from torch.nn import functional as F
from .persistent_state import observation_routes,discover_candidates
from torch.utils.checkpoint import checkpoint


def decode_persistent(objects,geometry,anchor_source,clouds,updater,identity,prior):
    c=objects.c
    if geometry['input_rgb'].shape[:2]!=(1,1) or len(clouds)!=1:raise ValueError('One causal frame per persistent decode')
    mixed=sum(F.layer_norm(x.detach().float(),(c.feature_dim,)) for x in geometry['features'])/4
    _,_,pixels,_=mixed.shape;gh,gw=geometry['grid'];assert pixels==gh*gw
    mem=objects.fusion_norm((objects.geometry_input(mixed[:,0])+objects.color_input(mixed[:,0]))/math.sqrt(2))
    q,pos,counts=objects.initialize_queries(mem,geometry,clouds)
    support=objects.last_query_support[0];d=counts[0];objects.last_query_counts=counts
    h,w=geometry['input_rgb'].shape[-2:];source=anchor_source[0,0].detach().long()
    xy=torch.stack(((source%w+.5)*2/w-1,(source//w+.5)*2/h-1),-1)
    grid=mem.transpose(1,2).reshape(1,c.object_dim,gh,gw)
    anchors=F.grid_sample(grid,xy[None,:,None],align_corners=False,padding_mode='border')[0,:,:,0].T
    words,previous,centers=updater.memory.ordered(q.device);nh=len(words)
    if not words:previous=q.new_empty((0,c.object_dim));centers=q.new_empty((0,3))
    # Identical perturbation distribution in each paired P1/P2 arm; labels never
    # choose perturbations. State retention itself is not changed by dropout.
    history_input=previous
    if objects.training and nh:
        drop=torch.rand(nh,device=q.device)<.1
        noisy=previous+torch.randn_like(previous)*.02*previous.std(-1,keepdim=True).clamp_min(1e-6)
        history_input=torch.where(drop[:,None],torch.zeros_like(previous),noisy)
    hp=q.new_zeros((1,nh,c.object_dim))
    spatial=q.new_zeros((nh,c.object_dim),dtype=torch.float32)
    reliability=q.new_zeros(nh,dtype=torch.float32);overlap=q.new_zeros((d,nh),dtype=torch.float32)
    if prior is not None:
        if tuple(prior['ids'])!=words:raise ValueError('Prior/state ordering mismatch')
        soft=prior['soft'].float();flat=soft.flatten(1)
        si=support['source_indices'];group=support['source_superpoint_ids']
        for j in range(d):
            select=group==j
            if select.any():overlap[j]=flat[:,si[select]].mean(-1)
        weights=F.interpolate(soft[:,None],size=(gh,gw),mode='bilinear',align_corners=False)[:,0].flatten(1)
        spatial=weights@mem[0].float()/weights.sum(-1,keepdim=True).clamp_min(1e-6)
        reliability=prior['object_confidence'].float()
        # Projected current feature content is a soft readout aid, not a gate.
        hp=(spatial*reliability[:,None])[None].to(q.dtype)
    initial_centers=objects.last_centers.clone()
    def layer_forward(layer,value,positions):
        if c.checkpoint_blocks and objects.training and torch.is_grad_enabled():
            return checkpoint(layer,value,mem,positions,use_reentrant=False)
        return layer(value,mem,positions)
    # a: historical and discovery queries interact. b: observations are decoded
    # independently, then pooled into a separate persistent readout.
    if updater.variant.endswith('a'):
        joint=torch.cat((history_input[None].to(q.dtype),q),1)
        positions=torch.cat((hp,pos),1)
        for layer in objects.layers:joint=layer_forward(layer,joint,positions)
        historical=joint[0,:nh];decoded_obs=joint[0,nh:nh+d];stuff=joint[0,nh+d:]
    else:
        for layer in objects.layers:q=layer_forward(layer,q,pos)
        decoded_obs=q[0,:d];stuff=q[0,d:]
        hist=history_input[None].to(q.dtype)
        if nh:
            for layer in objects.layers:hist=layer_forward(layer,hist,hp)
        historical=hist[0]
    # The A2 observation branch keeps its own many-to-one supervision.
    # Only a separate persistent readout receives unique-identity supervision.
    obs=decoded_obs
    births=updater(obs,obs,torch.zeros_like(obs),obs.new_ones(d),obs.new_zeros(d))
    def heads(tokens):
        classes=objects.classifier(tokens.to(anchors.dtype)).float()
        classes=torch.cat((torch.full_like(classes[:,:2],-1e4),classes[:,2:]),-1)
        logits=F.normalize(objects.anchor_projection(anchors),dim=-1)@F.normalize(objects.object_projection(tokens.to(anchors.dtype)),dim=-1).T*objects.logit_scale.exp().clamp(max=100)
        return classes,logits.float()
    oc,om=heads(obs);op=oc.softmax(-1);conf,cls=op.max(-1)
    candidate=(cls>=2)&(cls<20)&(conf>=.05)&((om.sigmoid()>=.5).sum(0)>0)
    candidate &= torch.isfinite(obs).all(-1)&torch.isfinite(om).all(0)&torch.isfinite(op).all(-1)
    words_tensor=torch.tensor(words,device=q.device,dtype=torch.long)
    routes=observation_routes(identity,obs,previous,words_tensor,cls,om.sigmoid(),candidate,overlap if prior is not None else None)
    observed=torch.zeros(nh,device=q.device,dtype=torch.bool);assoc_conf=q.new_zeros(nh,dtype=torch.float32)
    fused=previous.clone();state_centers=centers.clone();used=[];state_groups={}
    for state,group in routes['groups'].items():
        selected=group if updater.variant.endswith('b') else group[:1]
        ix=torch.tensor(selected,device=q.device);weight=routes['confidence'][ix].clamp_min(1e-6);weight=weight/weight.sum()
        observation=(obs[ix]*weight[:,None]).sum(0)
        # A reliable current observation is the readout base. Decoded history
        # modulates its residual; old state is retained exactly when unobserved.
        # Shared q_base for BOTH arms: current observation plus history decoded
        # against the current feature memory. Only C adds an extra residual.
        fused[state]=.5*observation+.5*historical[state]
        state_centers[state]=(initial_centers[ix]*weight[:,None]).sum(0)
        assoc_conf[state]=routes['confidence'][ix].max();observed[state]=True
        used.extend(group);state_groups[state]=tuple(selected)
    updated=updater(fused,historical,spatial,assoc_conf,reliability) if nh else previous
    # Unobserved records retain their exact state and are not valid current
    # candidates. Projection alone cannot manufacture a current observation.
    updated=torch.where(observed[:,None],updated,previous)
    all_tokens=torch.cat((updated,births,stuff),0)
    classes,logits=heads(all_tokens);stuff_ix=(nh+d,nh+d+1)
    fixed=classes.new_full((2,21),-1e4);fixed[0,0]=0;fixed[1,1]=0
    classes=torch.cat((classes[:nh+d],fixed),0)
    valid=torch.ones(nh+d+2,device=q.device,dtype=torch.bool);valid[:nh]=observed;valid[nh:nh+d]=candidate
    if updater.variant.endswith('b'):
        # Association alone never vetoes recovery. Current readouts carrying
        # the same proposed ID compete with history in the shared transition.
        discovery=discover_candidates(cls,om.sigmoid(),candidate,[],confidence=conf)
        valid[nh:nh+d]=False
        if discovery:valid[nh+torch.tensor(discovery,device=q.device)]=True
    proposed=torch.full((nh+d+2,),-1,device=q.device,dtype=torch.long)
    if nh:proposed[:nh]=words_tensor
    for state,group in routes['groups'].items():
        proposed[nh+torch.tensor(group,device=q.device)]=words[state]
    route_conf=classes.new_ones(nh+d+2);route_conf[:nh]=assoc_conf
    route_conf[nh:nh+d]=torch.where(routes['proposal']>=0,routes['confidence'],conf.detach())
    support=dict(support,supervision_mode=updater.variant,persistent_ids=words,
        persistent_query_indices=tuple(range(nh)),query_indices=torch.arange(d,device=q.device)+nh,
        query_centers=torch.cat((state_centers,initial_centers)),stuff_indices=stuff_ix,
        observation_indices=tuple(range(nh,nh+d)),observed_states=observed.detach(),
        proposed_ids=proposed,association_confidence=route_conf.detach(),state_matches=tuple((g[0],s) for s,g in state_groups.items()),
        history_queries=previous.detach(),observation_groups=state_groups,projected_state_count=nh,projected_visible_state_count=int((reliability>=.15).sum()),
        state_match_count=int(observed.sum()),state_observation_confidence_mean=float(assoc_conf.mean()) if nh else 0.,
        observation_class_logits=oc,observation_tokens=obs,observation_membership=om.sigmoid(),
        separate_persistent_readout=True,
        rejected_id_contenders=tuple(routes['rejected']),observation_id_log_probs=routes['output']['log_probs'].detach())
    objects.last_query_support=[support]
    mass=logits.sigmoid()[None,None]
    return dict(object_tokens=all_tokens[None,None],class_logits=classes[None,None],mask_logits=logits[None,None],
        token_membership=mass,gaussian_membership=mass.repeat_interleave(c.children,dim=2),query_valid=valid[None,None],query_support=[support])
