"""Evaluation loader never asks for additional training contexts."""
from scripts.train_dual_stream_v1 import build_batch as original_batch

def build_batch(opt,window,device,**unused):
    batch=original_batch(opt.evolve(num_input_views=2,num_views=2+len(window['novel'])),window,device)
    batch['generation_intrinsics']=batch['intrinsics_all'][:,:2]
    batch['generation_frame_ids']=batch['frame_ids'][:,:2]
    batch['understanding_context_views']=2
    assert batch['images_input'].shape[1]==2
    assert batch['generation_frame_ids'][0].tolist()==window['context']
    return batch
