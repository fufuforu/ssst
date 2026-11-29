import json
from pathlib import Path
import torch
from torch import nn
from b2.config import Config
from b2.objects import Understanding
from b2.state import concatenate
from streaming_v1.state import SpatialState,SemanticState
from streaming_v1.rendering import A2Renderer,understanding_maps


def spatial(frame,step):
    n=frame['decoded'].shape[1];device=frame['decoded'].device
    return SpatialState(frame['anchor_latent'],torch.arange(n,device=device)[None],frame['centers'],frame['radii'],
        frame['anchor_latent'],torch.ones(1,n,device=device,dtype=torch.bool),torch.full((1,n),step,device=device,dtype=torch.long))


def semantics(module,old,new_count,evidence,mass):
    m=evidence.shape[1];s=evidence.shape[-1]
    prior=evidence.new_zeros(1,m,s) if old is None else torch.cat((old.semantic_tokens,evidence.new_zeros(1,new_count,s)),1)
    conf=evidence.new_zeros(1,m,1) if old is None else torch.cat((old.semantic_confidence,evidence.new_zeros(1,new_count,1)),1)
    observed=mass.reshape(1,m,16,1).sum(2)>1e-6
    proposal=module.semantic_update(evidence.flatten(0,1).float(),prior.flatten(0,1).float()).reshape(1,m,s)
    validity=observed[...,0] if old is None else observed[...,0]|torch.cat((old.semantic_validity,observed.new_zeros(1,new_count)),1)
    return SemanticState(torch.where(observed,proposal,prior.float()),conf+mass.reshape(1,m,16,1).sum(2)/(mass.reshape(1,m,16,1).sum(2)+1),validity)


class FeatureRenderer(A2Renderer):
    """RGB is fixed for the screen, so train only the native feature render.

    Current views retain the original discrete identity assembly. Other loss
    views need continuous maps only. This is tested against the full path on
    the SAME cached inputs, avoiding a rerun of mutable upstream extraction.
    """
    def __init__(self,native):super().__init__(native);self.assemble_loss_views=False
    def render_understanding(self,pred,camera,k):
        # The CUDA rasterizer returns FP32. Normalize the probability dtype at
        # this boundary, retaining gradients through the casts for BF16 heads.
        view=torch.linalg.inv(camera).transpose(-1,-2)
        feature=self.native.render_feature_channels(pred['gaussians'].detach(),pred['membership'].float(),view,k)
        return understanding_maps(feature['images_pred'],feature['alphas_pred'],dict(pred,p_class=pred['p_class'].float()))
    def render_scene(self,pred,camera,k,assemble=True):
        render=self.render_understanding(pred,camera,k)
        if assemble or self.assemble_loss_views:
            from scripts.export_object_locus_v3_set_official import assemble_panoptic
            if pred['p_class'].shape[1]:
                with torch.no_grad():
                    sem,ins,_=assemble_panoptic(dict(region_mass=render['region_mass'],alpha=render['alpha'],
                        semantic_scores=render['semantic_scores'],p_class=pred['p_class'],instance_eligible=pred['active_mask'][0]))
                    ids=pred['object_ids'][0][(ins-1).clamp_min(0)]+1
                    ids=torch.where(ins>0,ids,torch.zeros_like(ids))
                    render.update(panoptic_semantic=sem[None],instance=ids[None],panoptic=((sem+1)*1000+ids)[None])
        return render


class QueryModel(nn.Module):
    def __init__(self,c,variant,renderer):
        super().__init__();self.c=c;self.variant=variant;self.understanding=Understanding(c);self.renderer=renderer
    def render(self,pred,camera,k,panoptic=True):return self.renderer.render_scene(pred,camera,k,assemble=panoptic)
    def forward(self,frames,reconstruction=None,initial_state=None):
        u=self.understanding;c=self.c
        if initial_state is None:
            objects=u.empty_objects(frames[0]['camera'].device)
            previous=None;old_sem=None;all_gs=[];all_decoded=[];recon_state=None;offset=0
        else:
            objects=initial_state['objects'];previous=initial_state['spatial'];old_sem=initial_state['semantic']
            all_gs=list(initial_state.get('gs_parts',[]));all_decoded=list(initial_state.get('decoded_parts',[]))
            recon_state=initial_state.get('reconstruction_state');offset=initial_state['step']
        outputs=[]
        for local_t,f in enumerate(frames):
            t=offset+local_t
            if reconstruction is not None:
                f,scene_gs,scene_decoded,scene_latent,recon_state=reconstruction.step(f,recon_state)
                if previous is not None:
                    all_gs=[scene_gs[:,:-16384]];all_decoded=[scene_decoded[:,:-1024]]
                    previous=SpatialState(scene_latent[:,:-1024],previous.token_ids,previous.anchor_centers,
                        previous.anchor_radii,scene_latent[:,:-1024],previous.valid_mask,previous.creation_step)
            candidate=spatial(f,t);old=objects
            csem=semantics(u,None,1024,f['candidate_evidence'],f['candidate_mass'])
            cgs=f['gs'];decoded=f['decoded'];history=None
            if self.variant in ('b2','v3'):
                proposals,indices=u.candidate_objects(csem,decoded,f['semantic'],list(f['masks']),f['pointmap'],f['mask_scores'])
            if self.variant=='b2':
                solo=u.associate(proposals,csem,cgs,decoded,candidate)
                if previous is not None:
                    with torch.no_grad():history=u.associate(old,old_sem,torch.cat(all_gs,1),torch.cat(all_decoded,1),previous)
                objects,matching=u.match_and_fuse(old,proposals,history,None if previous is None else f['full_mass'][:,:-16384])
                branch=dict(candidate_objects=proposals,matching=matching,source_masks=list(f['masks']))
            elif self.variant=='v3':
                evidence=[u.evidence(csem,decoded,candidate)]
                if previous is not None:evidence.append(u.evidence(old_sem,torch.cat(all_decoded,1),previous))
                objects,proposals,propagation=u.propagate(old,proposals,f['semantic'],evidence,f['camera'],f['k'])
                solo=u.associate(proposals,csem,cgs,decoded,candidate)
                branch=dict(candidate_objects=proposals,propagation=propagation,source_masks=list(f['masks']))
            else:
                objects,propagation=u.propagate(old,candidate,csem,previous,old_sem,f['camera'],f['k'])
                solo=u.associate(objects,csem,cgs,decoded,candidate)
                objects=u.update_geometry(objects,solo,candidate,f['candidate_mass'],propagation)
                branch=dict(slot_objects=objects,propagation=propagation)
            if self.variant!='v4':solo['mask_indices']=indices
            solo.update(c2w=f['camera'],intrinsics=f['k'],depth=f['depth'])
            if self.variant!='b2' and previous is not None:
                with torch.no_grad():history=u.associate(objects,old_sem,torch.cat(all_gs,1),torch.cat(all_decoded,1),previous)
            unified=candidate if previous is None else concatenate(previous,candidate)
            semantic=csem if previous is None else semantics(u,old_sem,1024,f['full_evidence'],f['full_mass'])
            all_gs.append(cgs);all_decoded.append(decoded)
            full=u.associate(objects,semantic,torch.cat(all_gs,1),torch.cat(all_decoded,1),unified)
            n=unified.latent_tokens.shape[1];device=cgs.device
            full.update(c2w=f['camera'],intrinsics=f['k'],depth=f['depth'],
                parent_token_ids=torch.arange(n,device=device).repeat_interleave(16)[None],
                child_indices=torch.arange(16,device=device).repeat(n)[None])
            # Admission is disabled. Types are measured from the current GS's
            # association with persistent slots; they NEVER decide retention.
            with torch.no_grad():
                membership=full['membership'][0,-16384:];value,slot=membership.max(-1)
                top=membership.topk(2,-1).values
                reliable=(value>=c.admission.association_min)&((top[:,0]-top[:,1])>=c.admission.association_margin)
                kinds=torch.full((16384,),3,device=device,dtype=torch.long);things=slot<c.max_objects
                kinds[reliable&~things]=2
                active_before=old.active_mask[0]
                if self.variant=='v4':active_before=propagation['occupied_before'][0]
                mask=reliable&things
                if self.variant=='v4':kinds[mask]=propagation['object_kinds'][slot[mask]]
                else:kinds[mask]=torch.where(active_before[slot[mask]],0,1)
            diagnostics=dict(novelty=cgs.new_ones(16384),token_novelty=cgs.new_ones(1024),redundant_ratio=0.,kind=kinds)
            outputs.append(dict(full=full,solo=solo,history=history,candidate_spatial=candidate,previous_objects=old,
                accepted=torch.ones(1024,device=device,dtype=torch.bool),admission=diagnostics,num_tokens=n,num_gaussians=n*16,
                candidate_mass=f['candidate_mass'],history_mass=None if not t else f['full_mass'][:,:-16384],semantic_state=semantic,
                reconstruction_tokens=None if recon_state is None else recon_state['tokens'],step=t,**branch))
            previous=unified;old_sem=semantic
        result=dict(spatial=previous,semantic=old_sem,objects=objects,step=offset+len(frames),reconstruction_state=recon_state)
        if reconstruction is None:result.update(gs_parts=all_gs,decoded_parts=all_decoded)
        return outputs,result


def make_config(root,variant):
    c=Config(**json.loads((Path(root)/'variants'/variant/'config.json').read_text()))
    c.dim=2048 # Restored native Spatial Tokens; understanding remains256D.
    c.global_batch=1;c.understanding_warmup_updates=1;c.understanding_weight=1.;c.lpips_weight=0.;c.pose_weight=0.;c.depth_weight=0.
    return c


def screen_loss(model,outputs,batch,step,total):
    import b2.losses as loss_module
    original=loss_module.rgb_terms
    # No fabricated PSNR: frozen reconstruction quality is logged from cache.
    loss_module.rgb_terms=lambda render,truth,indices,perceptual,c,weight:(outputs[0]['full']['gaussians'].sum()*0,{})
    try:loss,metrics=loss_module.sequence_loss(model,outputs,batch,None,step,total,diagnostic=False,bootstrap_total=total)
    finally:loss_module.rgb_terms=original
    metrics={k:v for k,v in metrics.items() if not any(s in k for s in ['novelty','redundant_gaussian_ratio']) and not k.startswith('loss/scene_reconstruction') and not k.startswith('loss/solo_reconstruction')}
    metrics['admission/enabled']=0.
    return loss,metrics
