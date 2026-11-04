"""Four Context RGB+K training; exactly two Contexts at evaluation."""
import torch
from scripts.instok_D_data import build_batch as four_context_batch
from scripts.train_dual_stream_v1 import build_batch as original_batch

def build_batch(opt,window,device,*,training=True,supervise_extra_contexts=False):
    if not training:
        # Deliberately do not call additions/four_context_batch for evaluation.
        batch=original_batch(opt.evolve(num_input_views=2,num_views=2+len(window['novel'])),window,device)
        batch['generation_intrinsics']=batch['intrinsics_all'][:,:2]
        batch['generation_frame_ids']=batch['frame_ids'][:,:2]
        batch['understanding_context_views']=2
        assert batch['images_input'].shape[1]==2
        return batch
    batch=four_context_batch(opt,window,device,supervise_contexts=supervise_extra_contexts)
    if not supervise_extra_contexts:
        # The new RGB/K contexts carry no extra GT semantic/instance supervision.
        for key in ['support_semantic_label','support_instance_label']:
            batch[key]=batch[key].clone();batch[key][:,2:]=-1
    assert batch['images_input'].shape[1]==4
    return batch
