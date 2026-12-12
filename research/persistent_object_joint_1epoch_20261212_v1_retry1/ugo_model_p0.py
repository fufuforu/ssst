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
        persistent=getattr(self.objects,'persistent_state',None)
        prior=None
        if persistent is not None and persistent.variant in ('P2','P3'):
            prior=persistent.project_scene(self.scene_records,geometry,self.ome,self.renderer,
                self.reconstruction,self.c.children,self.c.id_slots,self.c.image_size,
                self.c.backbone_size,self.c.ome_radius_floor)
        objects=self.objects(geometry,reconstruction['anchor_source'].detach(),
            reconstruction['object_superpoint_clouds'],persistent_state=persistent,
            identity=self.identity,state_prior=prior)
        if guide:guide.context=None
        return dict(geometry=geometry,**reconstruction,**objects)

    @torch.no_grad()
    def append_predicted(self,result):
        """Discrete causal history building only; no GT labels accepted."""
        if getattr(self.objects,'persistent_state',None) is not None:raise RuntimeError('Persistent variants require shared transition')
        c=self.c;features=result['object_tokens'][0,0];p=result['class_logits'][0,0].softmax(-1)
        confidence,classes=p.max(-1);membership=result['gaussian_membership'][0,0]
        k=result['geometry']['intrinsics'].clone();k[...,:2,:]*=c.image_size/c.backbone_size
        render=self.renderer(result['gaussians'][:,0],membership[None],result['geometry']['c2w'],k)
        meta=result['query_support'][0];thing=result['query_valid'][0,0].clone();thing[list(meta['stuff_indices'])]=False
        eligible,_=context_mask_nms(p,render['masks'][0,0],render['alpha'][0,0,0],thing,c.mask_nms_iou)
        local=assemble(render['masks'][0],render['alpha'][0],p,thing,meta['stuff_indices'],eligible)
        kept=local['kept'];ids=torch.full_like(classes,-1)
        meta=result['query_support'][0];persistent_indices=tuple(meta.get('persistent_query_indices',()))
        persistent_ids=tuple(meta.get('persistent_ids',()));stable=torch.zeros_like(kept)
        for q,word in zip(persistent_indices,persistent_ids):
            if bool(kept[q]):ids[q]=int(word);stable[q]=True
        for spid,stateid in meta.get('state_matches',()):
            q=len(persistent_ids)+int(spid)
            if bool(kept[q]):ids[q]=int(persistent_ids[int(stateid)]);stable[q]=True
        dynamic=kept&(~stable);out=self.identity.runtime(features[dynamic],self.memory);chosen,_=self.identity.assign(out,self.memory.used)
        ids[dynamic]=chosen
        votes=p[:,:20].clone();votes[:,:2]=0
        self.memory.append(features,ids,kept,votes,confidence,self.time)
        persistent=getattr(self.objects,'persistent_state',None)
        if persistent is not None:
            centers=meta['query_centers']
            for q in kept.nonzero().flatten().tolist():
                persistent.memory.commit(int(ids[q]),features[q],centers[q],p[q],confidence[q],self.time,True)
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
