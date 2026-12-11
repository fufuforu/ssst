"""GT is used after prediction only, to measure understanding/identity quality."""
import torch
from .losses import frame_loss


@torch.no_grad()
def diagnose_frames(model,frames,semantic,instance):
    rows=[];ious=[];correct=positive=0;unsupported=0
    for t,f in enumerate(frames):
        local=f['local_render'];match=frame_loss(f['class_logits'][0,0],local['masks'][0,0],semantic[t],instance[t],
            model.c,f['query_valid'][0,0],f['query_support'][0]);rows.append(match)
        qi,ki=match['positive_queries'],match['positive_gt_columns'];unsupported+=match['unsupported_GT_count']
        if len(qi):
            pm=(local['masks'][0,0,qi]>=.5)&(local['alpha'][0,0,0]>.05)
            gt=match['gt']['masks'][ki].bool();valid=match['gt']['valid']
            ious.extend((((pm & gt)&valid).flatten(1).sum(-1)/((pm|gt)&valid).flatten(1).sum(-1).clamp_min(1)).tolist())
            positive+=len(qi);correct+=int((f['class_logits'][0,0,qi].argmax(-1)==match['labels'][qi]).sum())
    # Feature padding only, so variable numbers of source superpoints are safe.
    width=max(f['object_tokens'].shape[2] for f in frames)
    features=torch.stack([torch.nn.functional.pad(f['object_tokens'][0,0],(0,0,0,width-f['object_tokens'].shape[2])) for f in frames])
    ids=torch.stack([torch.nn.functional.pad(r['matched_ids'],(0,width-len(r['matched_ids']))) for r in rows])
    valid=torch.stack([torch.nn.functional.pad(r['thing_valid'],(0,width-len(r['thing_valid'])),value=False) for r in rows])
    id_info=model.identity.training_clip(features,ids,valid,torch.Generator().manual_seed(42))
    eligible=id_info['eligible'];target=id_info['targets'];pred=id_info['logits'].argmax(-1)
    diagnostic=dict(local_mask_iou_sum=sum(ious),local_mask_iou_count=len(ious),matched_query_class_correct=correct,
        matched_query_count=positive,unsupported_GT_count=unsupported,
        effective_Thing_queries=sum(int(f['local_prediction']['kept'].sum()) for f in frames),context_frames=len(frames),
        id_teacher_forced_correct=int(((pred==target)&eligible).sum()),id_teacher_forced_count=int(eligible.sum()))
    for label,mask in [('existing',eligible&(target!=model.c.id_slots)),('new',eligible&(target==model.c.id_slots))]:
        diagnostic['id_teacher_forced_'+label+'_correct']=int(((pred==target)&mask).sum())
        diagnostic['id_teacher_forced_'+label+'_count']=int(mask.sum())
    return diagnostic


def foreground_void(predicted,semantic,instance):
    fg=(semantic>=2)&(semantic<20)&(instance>0)
    return dict(foreground_pixels=int(fg.sum()),foreground_void_pixels=int((fg&(predicted==255)).sum()))
