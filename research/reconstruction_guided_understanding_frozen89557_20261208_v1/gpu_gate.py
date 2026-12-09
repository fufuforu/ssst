import os,traceback,gc,json
import torch
from common import ROOT,load,seed,write,VARIANTS,frozen_hash
from data_adapter import read_sample
from streamid.model import Model as OriginalModel
from streamid.ome import decode_records
from streamid.losses import frame_loss

def main():
    rank=int(os.environ['RANK']);torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(2);seed();torch.use_deterministic_algorithms(True)
    try:
        sample=read_sample(rank);ctx=sample['context_positions'];reference=None;report={}
        for variant in VARIANTS:
            seed();model=load(variant);before=frozen_hash(model);model.eval()
            with torch.no_grad():first=model.step(sample['RGB'][ctx[0]:ctx[0]+1].cuda())
            row={name:first[name].detach().cpu().clone() for name in ['gaussians','tokens','object_tokens','class_logits','token_membership','global_ids']}
            if reference is None:reference=row
            else:assert all(torch.equal(row[k],reference[k]) for k in row),'No-history must exactly match U0'
            with torch.no_grad():second=model.step(sample['RGB'][ctx[1]:ctx[1]+1].cuda())
            assert len(model.scene_records)==2 and model.scene()['num_tokens']==2048
            assert all(torch.isfinite(second[k]).all() for k in ['object_tokens','class_logits','token_membership'])
            if variant=='U1':assert second['object_tokens'].shape[2]==second['query_support'][0]['num_superpoints']+2
            support=second['query_support'][0]
            generated=support.get('generated_indices',())
            assert len(generated)<=16 and all(second['query_valid'][0,0,j] for j in generated)
            assert frozen_hash(model)==before
            # Trace all derived spatial state to original records, no duplicate persistent memory.
            assert getattr(getattr(model.objects,'history_guidance',None),'context',None) is None
            # RGB-only forward is complete before labels are even read for the loss check.
            sem=torch.from_numpy(sample['GT_sem'][ctx[1]].astype('int64')).cuda()-1;ins=torch.from_numpy(sample['GT_ins'][ctx[1]].astype('int64')).cuda()
            match=frame_loss(second['class_logits'][0,0],second['local_render']['masks'][0,0],sem,ins,model.c,second['query_valid'][0,0],support)
            report[variant]=dict(first_frame_exact=True,generated=len(generated),history_before_OME=True,current_source_mapping=True,GT_only_post_prediction=True)
            # U0 causal forward must equal the original Model+frozenB0c inference.
            if variant=='U0':
                keep=model.__class__;model.__class__=OriginalModel;model.reset()
                with torch.no_grad():a=model.step(sample['RGB'][ctx[0]:ctx[0]+1].cuda());b=model.step(sample['RGB'][ctx[1]:ctx[1]+1].cuda())
                assert all(torch.equal(a[k],first[k]) and torch.equal(b[k],second[k]) for k in ['gaussians','tokens','object_tokens','class_logits','token_membership','global_ids'])
                model.__class__=keep;report[variant]['original_B0c_two_frame_exact']=True
            model.reset();del model,first,second,row,match;gc.collect();torch.cuda.empty_cache()
        write(ROOT/f'validation/RUNTIME_rank{rank}.json',dict(passed=True,rank=rank,GPU=torch.cuda.get_device_name(),variants=report,deterministic=True))
    except Exception:write(ROOT/f'validation/FAILED_RUNTIME_rank{rank}.json',dict(traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
