from pathlib import Path
import json
R=Path(__file__).resolve().parent
p=R/'source/streamid/objects.py';s=p.read_text()
s=s.replace("q,pos,counts=self.initialize_queries(memory[j:j+1],frame_geometry,[clouds[j]])", """q,pos,counts=self.initialize_queries(memory[j:j+1],frame_geometry,[clouds[j]])
            if getattr(self,'history_guidance',None):
                q,pos,support=self.history_guidance.generate_queries(q,pos,self.last_query_support[0],anchor_source[0,j],memory[j:j+1],clouds[j])
                self.last_query_support[0]=support""")
s=s.replace("logits=torch.einsum('bnd,bqd->bnq'", """if getattr(self,'history_guidance',None):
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
            logits=torch.einsum('bnd,bqd->bnq'""")
s=s.replace("# Same 21-row classifier schema/init;", """if getattr(self,'history_guidance',None):
                logits=self.history_guidance.complete(q[0],logits[0],anchor_source[0,j])[None]
            # Same 21-row classifier schema/init;""")
s=s.replace("content=self.sp_to_query(pooled['query'][0])", """self.last_centers=torch.cat((pooled['centers'][0],pooled['centers'][0].mean(0,keepdim=True).expand(2,-1))).detach()
            content=self.sp_to_query(pooled['query'][0])""")
p.write_text(s)
p=R/'source/streamid/losses.py';s=p.read_text()
s=s.replace("ki=scores.masked_fill(~allowed,-1)[qi].argmax(1)+2 if len(qi) else qi", """ki=scores.masked_fill(~allowed,-1)[qi].argmax(1)+2 if len(qi) else qi
        if 'query_indices' in support:
            indices=support['query_indices'];assert len(indices)==ns and indices.unique().numel()==ns
            qi=indices[qi]""")
p.write_text(s)
print('PATCHED objects hooks and explicit source-to-query map; all losses retained')
