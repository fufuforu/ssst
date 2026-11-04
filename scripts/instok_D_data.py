"""D-style four Context views, preserving original targets and GT render cameras."""
import torch
from scripts.train_dual_stream_v1 import build_batch as original_batch
from scripts.view24_protocol import additions

ALL_VIEW_KEYS=('images_all','semantic_label_all','instance_label_all','depth_gt_m_all','depth_gt_scene_all','depth_gt_valid_all','cam_view_all','intrinsics_all','masks_all','frame_ids')

def build_batch(opt,window,device,*,supervise_contexts=True):
    extra=additions(window);expanded=dict(window,novel=extra+list(window['novel']))
    # Original RGB hash belongs to the fixed six-view export, checked below.
    expanded.pop('expected_rgb_sha256',None)
    loader=opt.evolve(num_input_views=2,num_views=4+len(window['novel']))
    batch=original_batch(loader,expanded,device)
    assert batch['frame_ids'][0].cpu().tolist()==window['context']+extra+window['novel']
    gen_rgb=batch['images_all'][:,:4];gen_K=batch['intrinsics_all'][:,:4];gen_cam=batch['cam_view_all'][:,:4]
    batch['generation_frame_ids']=batch['frame_ids'][:,:4]
    batch['generation_intrinsics']=gen_K;batch['generation_cam_view_for_render_only']=gen_cam
    batch['support_semantic_label']=batch['semantic_label_all'][:,:4];batch['support_instance_label']=batch['instance_label_all'][:,:4]
    if not supervise_contexts:
        indices=torch.tensor([0,1]+list(range(4,batch['images_all'].shape[1])),device=device)
        for key in ALL_VIEW_KEYS:
            if key in batch:batch[key]=batch[key].index_select(1,indices)
    batch['images_input']=gen_rgb;batch['images_output']=batch['images_all'][:,4 if supervise_contexts else 2:]
    batch['intrinsics_input']=gen_K;batch['cam_view_input']=gen_cam
    batch['cam_to_world_input']=torch.linalg.inv(gen_cam.transpose(-1,-2))
    batch['understanding_context_views']=4 if supervise_contexts else 2
    if 'expected_rgb_sha256' in window and not supervise_contexts:
        import hashlib
        assert hashlib.sha256(batch['images_all'].float().cpu().contiguous().numpy().tobytes()).hexdigest()==window['expected_rgb_sha256']
    assert not set(extra)&set(window['context']+window['novel'])
    assert torch.equal(batch['images_input'][:,:2],batch['images_all'][:,:2])
    return batch
