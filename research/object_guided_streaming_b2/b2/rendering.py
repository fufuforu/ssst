# SPDX-License-Identifier: Apache-2.0
import torch
from streaming_v1.rendering import A2Renderer


class Renderer(A2Renderer):
    def render_scene(self,pred,camera,k):
        result=super().render_scene(pred,camera,k)
        n=pred['p_class'].shape[1]
        if n:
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
