"""Single-frame frontend microbatches; same full-sequence loss/ID/OME path.

No no_grad wrapper, no temporal detach, no TBPTT. The teacher is already frozen
by the original backbone. Student camera KV tensors retain their graph.
"""
import torch
from torch.nn import functional as F
from .model import Model


def merge_frame_results(rows):
    if not rows:raise ValueError('Empty clip')
    maximum=max(x['object_tokens'].shape[2] for x in rows)
    result={}
    objects={'object_tokens','class_logits','mask_logits','token_membership','gaussian_membership','query_valid','query_support'}
    for key in rows[0]:
        if key=='geometry':
            geometry={}
            for name,value in rows[0][key].items():
                values=[row[key][name] for row in rows]
                if name=='features':geometry[name]=[torch.cat([v[j] for v in values],1) for j in range(len(value))]
                elif torch.is_tensor(value):geometry[name]=torch.stack(values).mean() if value.ndim==0 else torch.cat(values,1)
                else:
                    if not all(v==value for v in values):raise ValueError('Changing static geometry field '+name)
                    geometry[name]=value
            result[key]=geometry
        elif key in objects:continue
        elif key=='object_superpoint_clouds':result[key]=[cloud for row in rows for cloud in row[key]]
        elif torch.is_tensor(rows[0][key]):result[key]=torch.cat([row[key] for row in rows],1)
        else:raise ValueError('Unhandled frontend field '+key)
    for key in ['object_tokens','class_logits','mask_logits','token_membership','gaussian_membership','query_valid']:
        values=[]
        for row in rows:
            value=row[key];q=row['object_tokens'].shape[2];pad=maximum-q
            if key=='class_logits':
                filler=value.new_full((1,1,pad,21),-1e4);filler[...,-1]=0;value=torch.cat((value,filler),2)
            elif key=='object_tokens':value=F.pad(value,(0,0,0,pad))
            elif key=='query_valid':value=F.pad(value,(0,pad),value=False)
            else:value=F.pad(value,(0,pad),value=-1e4 if key=='mask_logits' else 0)
            values.append(value)
        result[key]=torch.cat(values,1)
    result['query_support']=[support for row in rows for support in row['query_support']]
    return result


class SequentialFrontModel(Model):
    def forward(self,images,streaming=False):
        if streaming:return Model.forward(self,images,streaming=True)
        if images.shape[0]!=1:raise ValueError('One ordered clip per rank')
        self.backbone.reset();rows=[];counts=[];cache_peak=0
        try:
            for t in range(images.shape[1]):
                row=Model.forward(self,images[:,t:t+1],streaming=True)
                rows.append(row);counts.extend(self.objects.last_query_counts)
                cache_peak=max(cache_peak,self.backbone.cache_bytes())
            result=merge_frame_results(rows)
        finally:
            # Drop persistent references, not graph edges: differentiable KV
            # histories remain referenced by the student autograd graph.
            self.backbone.reset()
        self.objects.last_query_counts=counts
        self.last_frontend_cache_peak_bytes=cache_peak
        return result
