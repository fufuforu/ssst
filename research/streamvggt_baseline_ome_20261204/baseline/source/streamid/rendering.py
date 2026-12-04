"""The pinned existing SH1/gsplat renderer with probability-channel compositing."""
from types import SimpleNamespace
import torch


def add_void_background(mass,alpha):
    # Shapes [B,V,C,H,W], VOID is last. No division by alpha, which would
    # turn a tiny transparent splat into a certain foreground object.
    result=torch.cat((mass[:,:,:-1],mass[:,:,-1:]+1-alpha),2)
    return result/result.sum(2,keepdim=True).clamp_min(1e-8)


class Renderer:
    def __init__(self,size=256,near=.01,far=100.):
        from .vendor.local_renderer.sh1 import SH1Renderer
        self.native=SH1Renderer(SimpleNamespace(img_size=(size,size),znear=near,zfar=far,deferred_bp=False))

    def __call__(self,gs,features,c2w,k,detach_geometry_for_masks=False):
        view=torch.linalg.inv(c2w).transpose(-1,-2)
        intrinsics=torch.stack((k[...,0,0],k[...,1,1],k[...,0,2],k[...,1,2]),-1)
        with torch.autocast(gs.device.type,enabled=False):
            rgb=self.native.render(gs.float(),view.float(),gs.new_zeros(3),intrinsics.float())
            mask_gs=gs.detach() if detach_geometry_for_masks else gs
            masks=self.native.render_feature_channels(mask_gs.float(),features.float(),view.float(),intrinsics.float())
        return dict(rgb=rgb['images_pred'],depth=rgb['depths_pred'],alpha=masks['alphas_pred'],
            masks=add_void_background(masks['images_pred'],masks['alphas_pred']))


def global_channels(membership,classes,ids,slots,valid=None):
    """B=1, [N,Q+1] -> [N,slots+2stuff+void], without blending integer IDs."""
    n,q1=membership.shape
    out=membership.new_zeros(n,slots+3)
    for q in range(q1-1):
        if valid is not None and not bool(valid[q]): continue
        cls=int(classes[q]);word=int(ids[q])
        if cls<2: out[:,slots+cls]=out[:,slots+cls]+membership[:,q]
        elif cls<20 and 0<=word<slots: out[:,word]=out[:,word]+membership[:,q]
    out[:,-1]=1-out[:,:-1].sum(-1)
    return out


def panoptic(masks,memory,slots,threshold=.5):
    """Masks [V,slots+2+void,H,W]. Global class votes are deterministic sums."""
    v,_,h,w=masks.shape
    semantic=masks.new_zeros(v,20,h,w)
    semantic[:,:2]=masks[:,slots:slots+2]
    for word in sorted(memory.used):
        semantic=semantic+masks[:,word:word+1]*memory.consensus(word)[None,:,None,None]
    score,channel=masks.max(1)
    # Discrete panoptic labels must use the consensus of the winning identity.
    # A neighbouring object's semantic mass cannot change this ID's class.
    label=torch.full_like(channel,255)
    for word in sorted(memory.used):
        label=torch.where(channel==word,memory.consensus(word).argmax(),label)
    label=torch.where(channel==slots,torch.zeros_like(label),label)
    label=torch.where(channel==slots+1,torch.ones_like(label),label)
    confident=(channel<slots+2)&(score>=threshold)&(label<20)
    label=label.masked_fill(~confident,255)
    instance=torch.where(confident&(channel<slots)&(label>=2),channel+1,torch.zeros_like(channel))
    packed=torch.where(confident,(label+1)*1000+instance,torch.zeros_like(instance))
    return dict(semantic=label,instance=instance,panoptic=packed,semantic_scores=semantic)
