from pathlib import Path
r=Path(__file__).resolve().parent/'source/streamid'
p=r/'config.py';s=p.read_text().replace("understanding_memory: str = 'streamvggt_direct_spquery'","understanding_memory: str = 'a2_sigmoid_many_to_one_causal'")
s=s.replace('confidence_threshold: float = .5','confidence_threshold: float = .05').replace('min_mask_pixels: int = 16','min_mask_pixels: int = 1\n    support_purity: float = .5\n    mask_nms_iou: float = .7\n    alpha_threshold: float = .05\n    global_mask_weight: float = 1.')
p.write_text(s)
p=r/'objects.py';s=p.read_text().replace('frames=[];self.last_query_counts=[]','frames=[];supports=[];self.last_query_counts=[]')
s=s.replace("self.last_query_counts.extend(counts);mem=memory[j:j+1];nq=q.shape[1]","self.last_query_counts.extend(counts);supports.append(self.last_query_support[0]);mem=memory[j:j+1];nq=q.shape[1]")
a=s.index('            raw=torch.cat((logits,logits.new_zeros');b=s.index('        maxq=max(',a)
s=s[:a]+'''            # Same 21-row classifier schema/init; Thing queries use exactly
            # 18 Thing logits + no-object. Stuff seeds have fixed A2 roles.
            classes=self.classifier(q)
            classes=torch.cat((torch.full_like(classes[...,:2],-1e4),classes[...,2:]),-1)
            ns=counts[0]
            fixed=classes.new_full((1,2,21),-1e4);fixed[0,0,0]=0;fixed[0,1,1]=0
            classes=torch.cat((classes[:,:ns],fixed,classes[:,ns+2:]),1)
            frames.append((q,classes,logits,logits.sigmoid()))
'''+s[b:]
s=s.replace('for q,classes,logits,mass,void in frames:','for q,classes,logits,mass in frames:')
s=s.replace("outmember.append(torch.cat((F.pad(mass,(0,pad)),void),-1))","outmember.append(F.pad(mass,(0,pad)))")
s=s.replace("mask_logits=torch.stack(outlogit,1),token_membership=membership,","mask_logits=torch.stack(outlogit,1),token_membership=membership,query_support=supports,")
s=s.replace("gh,gw=geometry['grid'];height,width=geometry['input_rgb'].shape[-2:];c=self.c;rows=[];positions=[];counts=[]","gh,gw=geometry['grid'];height,width=geometry['input_rgb'].shape[-2:];c=self.c;rows=[];positions=[];counts=[];self.last_query_support=[]")
s=s.replace("number=pooled['query'].shape[1]","number=pooled['query'].shape[1]\n            self.last_query_support.append(dict(source_indices=source.detach(),source_superpoint_ids=pooled['source_superpoint_ids'].detach(),num_superpoints=number,stuff_indices=(number,number+1)))")
p.write_text(s)
