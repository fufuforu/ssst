"""One prediction-only transition for both training prefixes and RGB inference."""
import torch
from ugo_model_p0 import GuidedModel as P0GuidedModel
from streamid.rendering import context_mask_nms,assemble,global_channels,panoptic
from streamid.ome import record_from_frame

class GuidedModel(P0GuidedModel):
    def forward_frame(self,images):
        with torch.no_grad():
            geometry=self.backbone(images,streaming=True);reconstruction=self.reconstruction(geometry)
        guide=getattr(self.objects,'history_guidance',None)
        if guide:
            guide.set_context(self.scene_records,reconstruction,geometry,self.ome,self.renderer,self.reconstruction)
        persistent=getattr(self.objects,'persistent_state',None)
        prior=None
        if persistent is not None and persistent.variant.startswith('P2'):
            prior=persistent.project_scene(self.scene_records,geometry,self.ome,self.renderer,
                self.reconstruction,self.c.children,self.c.id_slots,self.c.image_size,
                self.c.backbone_size,self.c.ome_radius_floor)
        objects=self.objects(geometry,reconstruction['anchor_source'].detach(),
            reconstruction['object_superpoint_clouds'],persistent_state=persistent,
            identity=self.identity,state_prior=prior)
        if guide:guide.context=None
        return dict(geometry=geometry,**reconstruction,**objects)

    @torch.no_grad()
    def transition(self,result,online=False):
        c=self.c;meta=result['query_support'][0]
        features=result['object_tokens'][0,0];p=result['class_logits'][0,0].softmax(-1)
        confidence,classes=p.max(-1);membership=result['gaussian_membership'][0,0]
        geometry=result['geometry'];k=geometry['intrinsics'].clone();k[...,:2,:]*=c.image_size/c.backbone_size
        render=self.renderer(result['gaussians'][:,0],membership[None],geometry['c2w'],k)
        thing=result['query_valid'][0,0].clone();thing[list(meta['stuff_indices'])]=False
        eligible,scores=context_mask_nms(p,render['masks'][0,0],render['alpha'][0,0,0],thing,c.mask_nms_iou)
        after_nms=eligible.clone()
        local=assemble(render['masks'][0],render['alpha'][0],p,thing,meta['stuff_indices'],eligible)
        candidates=local['kept'];proposal=meta['proposed_ids'].clone();duplicate_claims=0;split_conflicts=0
        binary=render['masks'][0,0]>=.5
        # Historical and discovery claims compete in ONE namespace. No stable-ID
        # bypass. Mask-overlapping losers are duplicates; disjoint contenders can
        # become NEW, rather than corrupt the claimed state or disappear.
        for word in proposal[candidates&(proposal>=0)].unique().tolist():
            group=(candidates&(proposal==word)).nonzero().flatten()
            if len(group)<2:continue
            duplicate_claims+=len(group)-1
            weights=scores[group]*meta['association_confidence'][group].clamp_min(1e-6)
            winner=int(group[weights.argmax()])
            for q in group.tolist():
                if q==winner:continue
                iou=(binary[q]&binary[winner]).sum()/(binary[q]|binary[winner]).sum().clamp_min(1)
                if int(classes[q])==int(classes[winner]) and float(iou)>=.3:eligible[q]=False
                else:proposal[q]=-1;split_conflicts+=1
        local=assemble(render['masks'][0],render['alpha'][0],p,thing,meta['stuff_indices'],eligible)
        kept=local['kept'];ids=torch.full_like(classes,-1)
        stable=kept&(proposal>=0);ids[stable]=proposal[stable]
        free=[word for word in range(c.id_slots) if word not in self.memory.used and word not in set(ids[stable].tolist())]
        birth=(kept&(~stable)).nonzero().flatten()
        if len(birth)>len(free):raise OverflowError('Persistent ID capacity exhausted; no recycling')
        if len(birth):ids[birth]=torch.tensor(free[:len(birth)],device=ids.device)
        committed=ids[kept].tolist()
        if len(set(committed))!=len(committed):raise AssertionError('Duplicate ID reached commit')
        # Log actual production gate outputs for observation rows; persistent rows
        # inherit predicted words and never receive GT words.
        logits=features.new_full((1,len(classes),c.id_slots+1),-1e4,dtype=torch.float32);logits[...,-1]=0
        nh=len(meta['persistent_ids']);d=meta['num_superpoints']
        if d:logits[0,nh:nh+d]=meta['observation_id_log_probs']
        for q,word in enumerate(meta['persistent_ids']):
            cf=meta['association_confidence'][q].clamp(1e-6,1-1e-6)
            logits[0,q,int(word)]=cf.log();logits[0,q,-1]=(1-cf).log()
        votes=p[:,:20].clone();votes[:,:2]=0
        old_used=set(self.memory.used)
        self.memory.append(features,ids,kept,votes,confidence,self.time)
        persistent=self.objects.persistent_state
        for q in kept.nonzero().flatten().tolist():
            persistent.memory.commit(int(ids[q]),features[q],meta['query_centers'][q],p[q],confidence[q],self.time,True)
        meta['committed_query_ids']={int(q):int(ids[q]) for q in kept.nonzero().flatten().tolist()}
        meta['duplicate_update_attempts']=duplicate_claims;meta['duplicate_commits']=0
        meta['split_id_conflicts']=split_conflicts
        active=kept.clone();active[list(meta['stuff_indices'])]=True
        channels=global_channels(membership,classes,ids,c.id_slots,active)
        record=record_from_frame(result,0,channels,c.children,c.ome_median_iterations)
        record={key:value.detach() for key,value in record.items()}
        self.scene_records,_,self.ome_stats=self.ome.append(self.scene_records,record,self.reconstruction)
        self.time+=1
        out=dict(result,assignment_debug=dict(duplicate_claims=duplicate_claims,duplicate_commits=0,split_conflicts=split_conflicts),
            filter_stages=dict(readout_candidates=thing.detach().clone(),after_mask_nms=after_nms,
                after_id_competition=eligible.detach().clone(),committed=kept.detach().clone()),
            ome_stats=dict(self.ome_stats),local_render=render,local_prediction=local,global_ids=ids,id_logits=logits,valid_queries=active,
            num_new_instances=len(set(committed)-old_used),num_active_global_ids=len(self.memory.used))
        if online:
            scene=self.scene();rendered=self.renderer(scene['gaussians'],scene['channels'],geometry['c2w'],k)
            out.update(online_render=rendered,online_prediction=panoptic(rendered['masks'][0],self.memory,c.id_slots,alpha=rendered['alpha'][0]))
        return out

    @torch.no_grad()
    def append_predicted(self,result):
        if getattr(self.objects,'persistent_state',None) is None:return super().append_predicted(result)
        return self.transition(result,online=False)

    @torch.no_grad()
    def step(self,image):
        if getattr(self.objects,'persistent_state',None) is None:return super().step(image)
        if self.training:raise RuntimeError('Free-running step requires eval mode')
        if image.ndim!=4 or image.shape[0]!=1:raise ValueError('One RGB frame [1,3,H,W]')
        return self.transition(self.forward_frame(image[:,None]),online=True)
