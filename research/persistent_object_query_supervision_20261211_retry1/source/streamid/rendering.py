"""Independent sigmoid channels, A2 alpha conditioning and panoptic assembly.

There is no normalized query distribution and no VOID feature channel. Void is
computed only by assembly: no eligible candidate with membership>=.5, alpha>.05,
or a candidate removed by the A2 competition-area test.
"""
from types import SimpleNamespace
import torch


def alpha_normalize_membership(mass,alpha):
    return torch.where(alpha>0,mass/alpha.clamp_min(1e-6),torch.zeros_like(mass)).clamp(0,1)


class Renderer:
    def __init__(self,size=256,near=.01,far=100.):
        from .vendor.local_renderer.sh1 import SH1Renderer
        self.native=SH1Renderer(SimpleNamespace(img_size=(size,size),znear=near,zfar=far,deferred_bp=False))
        from .camera_rgb_renderer import camera_gradient_renderer
        self.camera_gradient_native=camera_gradient_renderer(self.native)
    def __call__(self,gs,features,c2w,k,detach_geometry_for_masks=False,differentiate_intrinsics=False):
        view=torch.linalg.inv(c2w).transpose(-1,-2)
        intr=torch.stack((k[...,0,0],k[...,1,1],k[...,0,2],k[...,1,2]),-1)
        with torch.autocast(gs.device.type,enabled=False):
            rgb_renderer=self.camera_gradient_native if differentiate_intrinsics else self.native
            rgb=rgb_renderer.render(gs.float(),view.float(),gs.new_zeros(3),intr.float())
            mg,mv,mk=(gs.detach(),view.detach(),intr.detach()) if detach_geometry_for_masks else (gs,view,intr)
            masks=self.native.render_feature_channels(mg.float(),features.float(),mv.float(),mk.float())
        return dict(rgb=rgb['images_pred'],depth=rgb['depths_pred'],alpha=masks['alphas_pred'],
            masks=alpha_normalize_membership(masks['images_pred'],masks['alphas_pred']))


def global_channels(membership,classes,ids,slots,valid=None):
    """Per-GS maximum over duplicate positive queries, not probability summation.

    Across time, GS are concatenated and rasterized ONCE, then divided by the
    joint scene alpha ONCE. Already-normalized per-frame masks are never summed.
    """
    if membership.shape[-1]!=len(classes):raise ValueError('Sigmoid channels must have Q columns, no void')
    channels=[]
    if valid is None:valid=torch.ones_like(classes,dtype=torch.bool)
    for word in range(slots+2):
        if word<slots:keep=valid&(classes>=2)&(classes<20)&(ids==word)
        else:keep=valid&(classes==word-slots)
        channels.append(membership[:,keep].amax(-1) if bool(keep.any()) else membership.sum(-1)*0)
    return torch.stack(channels,-1)


@torch.no_grad()
def context_mask_nms(p,regions,alpha,thing_valid,iou_threshold=.7):
    """A2 class-aware NMS, adapted from joint Context2 to the CURRENT frame only."""
    prob,cls=p[:,2:20].max(-1)
    eligible=thing_valid&(p.argmax(-1)!=20)&(prob>=.05)
    masks=(regions>=.5)&(alpha>.05)
    flat=masks.flatten(1);area=flat.sum(1);eligible &= area>0
    scores=prob*(regions.flatten(1)*flat).sum(1)/area.clamp_min(1)
    keep=torch.zeros_like(eligible);selected=[]
    for q in torch.argsort(scores,descending=True,stable=True).tolist():
        if not bool(eligible[q]):continue
        peers=[j for j in selected if int(cls[j])==int(cls[q])]
        if peers:
            inter=(flat[peers]&flat[q]).sum(1)
            iou=inter/(area[peers]+area[q]-inter).clamp_min(1)
            if bool((iou>iou_threshold).any()):continue
        keep[q]=True;selected.append(q)
    return keep,scores


@torch.no_grad()
def assemble(regions,alpha,p,thing_valid,stuff_indices,eligible):
    """Exact A2 candidate/score/competition-area/void rules, generalized slots.

    p uses internal20classes + noobj; regions[V,Q,H,W]. Stuff order may lie
    between source queries and fallback queries. Output IDs are q+1 for Things.
    """
    v,q,h,w=regions.shape;sem=torch.full((v,h,w),255,device=regions.device,dtype=torch.long)
    ins=torch.zeros_like(sem);kept=torch.zeros(q,device=regions.device,dtype=torch.bool)
    cls=p[:,2:20].argmax(-1)+2;prob=p[:,2:20].max(-1).values
    for j in range(v):
        candidates=(regions[j]>=.5)&(alpha[j,0]>.05)&eligible[:,None,None]
        scores=regions[j]*prob[:,None,None]
        for c,index in enumerate(stuff_indices):
            candidates[index]=(regions[j,index]>=.5)&(alpha[j,0]>.05)
            scores[index]=regions[j,index]
        maximum,winner=scores.masked_fill(~candidates,-1).max(0);has=maximum>=0
        raw=candidates.flatten(1).sum(-1)
        for k in thing_valid.nonzero().flatten().tolist():
            if not bool(eligible[k]) or not int(raw[k]):continue
            won=(winner==k)&has
            if float(won.sum())/int(raw[k])<.5:has &= winner!=k
        for k in thing_valid.nonzero().flatten().tolist():
            take=has&(winner==k)
            if bool(take.any()):kept[k]=True
            sem[j][take]=cls[k];ins[j][take]=k+1
        for c,index in enumerate(stuff_indices):
            take=has&(winner==index);sem[j][take]=c
    return dict(semantic=sem,instance=ins,kept=kept)


@torch.no_grad()
def panoptic(masks,memory,slots,threshold=.5,alpha=None):
    if masks.shape[1]!=slots+2 or alpha is None:raise ValueError('Independent channels require explicit joint alpha')
    p=masks.new_zeros(slots+2,21);eligible=torch.zeros(slots+2,device=masks.device,dtype=torch.bool)
    for word in sorted(memory.used):
        p[word,:20]=memory.probabilities(word);p[word,20]=(1-p[word,:20].sum()).clamp_min(0)
        eligible[word]=(p[word].argmax()!=20)&(p[word,2:20].max()>=.05)
    p[slots,0]=p[slots+1,1]=1
    things=torch.arange(slots+2,device=masks.device)<slots
    out=assemble(masks,alpha,p,things,(slots,slots+1),eligible)
    semantic=torch.einsum('vqhw,qc->vchw',masks,p[:,:20])
    semantic/=semantic.sum(1,keepdim=True).clamp_min(1e-6)
    packed=torch.where(out['semantic']<20,(out['semantic']+1)*1000+out['instance'],torch.zeros_like(out['instance']))
    return dict(semantic=out['semantic'],instance=out['instance'],panoptic=packed,semantic_scores=semantic)
