import torch
from torch import nn
from .reconstruction import Reconstruction
from .objects import Objects
from .identity import Identity,ObjectMemory,assign_words
from .explicit_identity import ExplicitIdentity
from .rendering import global_channels,context_mask_nms,assemble,panoptic
from .ome import ObjectMemoryExpansion,record_from_frame,decode_records


class Model(nn.Module):
    def __init__(self,c,backbone,renderer=None):
        super().__init__();self.c=c
        self.backbone=backbone;self.renderer=renderer
        self.reconstruction=Reconstruction(c);self.objects=Objects(c)
        legacy=Identity(c);self.identity=ExplicitIdentity(c,legacy.input_projection.state_dict());del legacy
        self.ome=ObjectMemoryExpansion(c)
        self.reset()

    def reset(self):
        self.backbone.reset()
        self.memory=ObjectMemory();self.scene_frames=[];self.scene_records=[];self.time=0
        persistent=getattr(self.objects,'persistent_state',None)
        if persistent is not None:persistent.clear()

    def forward(self,images,streaming=False):
        geometry=self.backbone(images,streaming=streaming)
        reconstruction=self.reconstruction(geometry)
        return dict(geometry=geometry,**reconstruction,**self.objects(geometry,reconstruction['anchor_source'].detach(),reconstruction['object_superpoint_clouds']))

    @torch.no_grad()
    def step(self,image):
        if getattr(self.objects,'persistent_state',None) is not None:raise RuntimeError('Persistent variants must use GuidedModel.step and its shared transition')
        if self.training: raise RuntimeError('Free-running step requires eval mode')
        if image.ndim!=4 or image.shape[0]!=1: raise ValueError('One RGB frame only, [1,3,H,W]')
        if self.renderer is None: raise RuntimeError('Mask visibility filtering requires the real renderer')
        result=self(image[:,None],streaming=True);c=self.c
        features=result['object_tokens'][0]
        p=result['class_logits'][0,0].softmax(-1)
        confidence,classes=p.max(-1)
        gs=result['gaussians'][:,0];membership=result['gaussian_membership'][:,0]
        geometry=result['geometry'];k=geometry['intrinsics'].clone()
        k[...,:2,:]*=c.image_size/c.backbone_size
        render=self.renderer(gs,membership,geometry['c2w'],k)
        meta=result['query_support'][0]
        thing_query=result['query_valid'][0,0].clone();thing_query[list(meta['stuff_indices'])]=False
        eligible,nms_scores=context_mask_nms(p,render['masks'][0,0],render['alpha'][0,0,0],thing_query,c.mask_nms_iou)
        local=assemble(render['masks'][0],render['alpha'][0],p,thing_query,meta['stuff_indices'],eligible)
        # Deduplicate and apply A2 competition-area pruning BEFORE ID assignment.
        things=local['kept'];active=things.clone();active[list(meta['stuff_indices'])]=True
        assignment_debug={};ids=torch.full_like(classes,-1)
        if getattr(self.identity,'is_explicit',False):
            persistent_indices=tuple(meta.get('persistent_query_indices',()))
            persistent_ids=tuple(meta.get('persistent_ids',()))
            stable=torch.zeros_like(things)
            for q,word in zip(persistent_indices,persistent_ids):
                if bool(things[q]):ids[q]=int(word);stable[q]=True
            for spid,stateid in meta.get('state_matches',()):
                q=len(persistent_ids)+int(spid)
                if bool(things[q]):ids[q]=int(persistent_ids[int(stateid)]);stable[q]=True
            dynamic=things&(~stable)
            output=self.identity.runtime(features[0,dynamic],self.memory)
            chosen,assignment_debug=self.identity.assign(output,self.memory.used);ids[dynamic]=chosen
            logits=features.new_full((1,len(classes),c.id_slots+1),-1e4);logits[...,-1]=0
            logits[0,dynamic]=output['log_probs'].to(logits.dtype)
            for q,word in zip(persistent_indices,persistent_ids):
                logits[0,q,int(word)]=0.;logits[0,q,-1]=-4.
            assignment_debug['pNEW']=output['p_new'].detach().cpu().tolist()
            assignment_debug['persistent_queries']=len(persistent_indices)
        else:
            logits=features.new_full((1,len(classes),c.id_slots+1),-1e4);logits[...,-1]=0
            if self.memory.features:
                history,ht,hi,hv=self.memory.tensors()
                times=torch.full((1,len(classes)),self.time,device=image.device,dtype=torch.long)
                logits=self.identity(features,times,things[None],history,ht,hi,hv)
            ids=torch.full_like(classes,-1)
            ids[things]=assign_words(logits[0,things],self.memory.used,c.id_slots,c.id_threshold)
        new_count=len(set(ids[things].tolist())-self.memory.used)
        # No-object and Stuff never enter ordinary identity memory.
        # Vote only among Thing classes for assigned instance IDs.
        class_distribution=p[:,:20].clone();class_distribution[:,:2]=0
        # Keep the original Thing probabilities, including their noobj deficit.
        self.memory.append(features[0],ids,things,class_distribution,confidence,self.time)
        persistent=getattr(self.objects,'persistent_state',None)
        if persistent is not None:
            centers=meta['query_centers']
            for q in things.nonzero().flatten().tolist():
                word=int(ids[q])
                persistent.memory.commit(word,features[0,q],centers[q],p[q],confidence[q],self.time,True)
        channels=global_channels(membership[0],classes,ids,c.id_slots,active)[None]
        # Keep each emitted frame immutable; OME updates functional scene records.
        frame=dict(gaussians=gs.detach().clone(),channels=channels.detach().clone(),
            tokens=result['tokens'][:,0].detach().clone(),ids=ids.detach().clone())
        record=record_from_frame(result,0,channels[0],c.children,c.ome_median_iterations)
        self.scene_records,_,self.ome_stats=self.ome.append(self.scene_records,record,self.reconstruction)
        self.scene_frames.append(frame);self.time+=1
        online_scene=self.scene()
        online=self.renderer(online_scene['gaussians'],online_scene['channels'],geometry['c2w'],k)
        online_prediction=panoptic(online['masks'][0],self.memory,c.id_slots,alpha=online['alpha'][0])
        return dict(result,assignment_debug=assignment_debug,ome_stats=dict(self.ome_stats),local_render=render,local_prediction=local,online_render=online,online_prediction=online_prediction,global_ids=ids,id_logits=logits,valid_queries=active,
            num_new_instances=new_count,num_active_global_ids=len(self.memory.used))

    def scene(self):
        if not self.scene_records:raise ValueError('Scene is empty')
        return decode_records(self.reconstruction,self.scene_records,self.c.children)

    def training_scenes(self,result,channels):
        """Return immutable causal scene snapshots, before each future update.

        Snapshots are decoded immediately after each append. Re-rendering an
        earlier Online Context from final records would leak future updates.
        training.step separately re-renders historical observations as an
        auxiliary loss; it never replaces these saved Online snapshots.
        """
        records=[];scenes=[];statistics=[];k=self.c.tokens_per_frame*self.c.children
        for t in range(result['tokens'].shape[1]):
            current=record_from_frame(result,t,channels[0,t*k:(t+1)*k],self.c.children,self.c.ome_median_iterations)
            records,_,stats=self.ome.append(records,current,self.reconstruction)
            scene=decode_records(self.reconstruction,records,self.c.children)
            assert scene['num_tokens']==(t+1)*self.c.tokens_per_frame,'Every frame must append ALL1024 tokens once'
            scenes.append(scene);statistics.append(stats)
        metrics={key:sum(s[key] for s in statistics) for key in statistics[0]}
        metrics['scene_tokens']=scenes[-1]['num_tokens']
        return scenes,metrics
