import torch
from streaming_v1.rendering import A2Renderer,understanding_maps


class Renderer(A2Renderer):
    def __init__(self,native,checkpoint_rendering=True):
        super().__init__(native);self.checkpoint_rendering=checkpoint_rendering
        self.fast_paths=False # False restores the original contribution/assembly work for comparisons.

    def _run(self,fn,*args):
        if self.checkpoint_rendering and torch.is_grad_enabled() and any(x.requires_grad for x in args):
            from torch.utils.checkpoint import checkpoint
            return checkpoint(fn,*args,use_reentrant=False)
        return fn(*args)

    def _features(self,pred,view,k):
        return self._run(self.native.render_feature_channels,pred['gaussians'].detach(),pred['membership'],view,k)

    def render_understanding(self,pred,camera,k):
        view=torch.linalg.inv(camera).transpose(-1,-2)
        feature=self._features(pred,view,k)
        return understanding_maps(feature['images_pred'],feature['alphas_pred'],pred)

    def contribution_mass(self,gs,camera,k):
        # This branch is used for detached admission/visibility only. Keep the
        # semantic lift unchanged: it still needs evidence AND mass gradients.
        ones=gs.new_ones(gs.shape[0],1,*self.native.opt.img_size)
        if not self.fast_paths:
            return self.lift(ones,gs,camera,k)[1]
        from tokengs.models.object_locus_panoptic_v1_lift import RendererTranspose
        view=torch.linalg.inv(camera).transpose(-1,-2)[:,None]
        with torch.no_grad(),torch.autocast(gs.device.type,enabled=False):
            return RendererTranspose.apply(ones[:,None].float(),gs.float(),view,k[:,None],self.native)

    def render_loss_view(self,pred,camera,k):
        return self.render_scene(pred,camera,k,panoptic=not self.fast_paths)

    def render_scene(self,pred,camera,k,panoptic=True):
        view=torch.linalg.inv(camera).transpose(-1,-2)
        gs=pred['gaussians']
        def rgb(g,v,intrinsics):return self.native.render(g,v,g.new_zeros(3),intrinsics)
        rgb_result=self._run(rgb,gs,view,k)
        feature=self._features(pred,view,k)
        result=dict(rgb_result,**understanding_maps(feature['images_pred'],feature['alphas_pred'],pred))
        n=pred['p_class'].shape[1]
        if n and panoptic:
            from scripts.export_object_locus_v3_set_official import assemble_panoptic
            with torch.no_grad():
                value=dict(region_mass=result['region_mass'],alpha=result['alpha'],
                           semantic_scores=result['semantic_scores'],p_class=pred['p_class'],
                           instance_eligible=pred['active_mask'][0])
                sem,instance,_=assemble_panoptic(value)
                # Export slots carry immutable persistent IDs. Map explicitly so
                # future slot policies cannot silently change displayed IDs.
                slot=(instance-1).clamp_min(0)
                mapped=pred['object_ids'][0][slot]+1
                instance=torch.where(instance>0,mapped,torch.zeros_like(instance))
                result.update(panoptic_semantic=sem[None],instance=instance[None],
                              panoptic=((sem+1)*1000+instance)[None])
        return result
