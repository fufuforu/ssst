"""A2 schedules; geometry penalties use one shared StreamVGGT gauge."""
import math
import torch
from torch.nn import functional as F

def schedule(update,total):
    warm=max(1,math.ceil(.05*total));phase=max(0.,(update-warm)/max(1,total-warm))
    lr=1e-4*(min(1.,(update+1)/warm) if update<warm else .1+.9*.5*(1+math.cos(math.pi*phase)))
    early=max(0.,1-update/max(1,math.ceil(total/15)))
    lp=.05*min(1.,max(0.,(update-total/3)/max(1,total/6)))
    return dict(lr=lr,chamfer=early,opacity=.1*early,lpips=lp)

def ssim_loss(pred,truth):
    with torch.autocast(pred.device.type,enabled=False):
        pred=pred.float();truth=truth.float();x=torch.arange(11,device=pred.device,dtype=pred.dtype)-5
        g=torch.exp(-x.square()/(2*1.5**2));g=g/g.sum();kernel=(g[:,None]*g[None]).expand(3,1,11,11).contiguous()
        avg=lambda a:F.conv2d(a,kernel,padding=5,groups=3)
        mx,my=avg(pred),avg(truth);vx,vy=avg(pred*pred)-mx*mx,avg(truth*truth)-my*my;cov=avg(pred*truth)-mx*my
        return (1-(((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))).mean())/2

def geometry_terms(gs,geometry,chamfer_enabled=True):
    with torch.autocast(gs.device.type,enabled=False):
        points=gs[0,:,:3].float();k=geometry['intrinsics'][0].float();c2w=geometry['c2w'][0].float()
        w2c=torch.linalg.inv(c2w);xyz=torch.einsum('vij,nj->vni',w2c[:,:3,:3],points)+w2c[:,:3,3][:,None]
        z=xyz[...,2];height,width=geometry['points'].shape[2:4]
        uv=torch.einsum('vij,vnj->vni',k,xyz)
        uv=uv[...,:2]/z[...,None].clamp_min(.01)
        bound=F.relu((uv[...,0]/width*2-1).abs()-1)+F.relu((uv[...,1]/height*2-1).abs()-1)
        visibility=torch.where(z>.01,bound,torch.ones_like(bound)).amin(0).mean()
        chamfer=points.sum()*0
        if chamfer_enabled:
            cloud=geometry['points'].detach().float().reshape(-1,3);conf=geometry['confidence'].detach().float().reshape(-1)
            depth=geometry['depth'].detach().float().reshape(-1)
            valid=torch.isfinite(cloud).all(-1)&torch.isfinite(conf)&torch.isfinite(depth)&(depth>0)
            cloud=cloud[valid];conf=conf[valid]
            if not len(cloud):raise ValueError('No valid predicted support')
            cloud=cloud[conf>=torch.quantile(conf,.2)]
            cloud=cloud[torch.linspace(0,len(cloud)-1,min(4096,len(cloud)),device=cloud.device).long()]
            pred=points[torch.linspace(0,len(points)-1,min(4096,len(points)),device=points.device).long()]
            def nearest(a,b):
                with torch.no_grad():ids=torch.cat([torch.cdist(part[None],b[None]).squeeze(0).argmin(-1) for part in a.split(512)])
                return (a-b[ids]).square().sum(-1).mean()
            # Squared-distance regularization is made dimensionless: do not
            # transplant A2's metric .15-units gauge into StreamVGGT outputs.
            scale2=(cloud-cloud.mean(0)).square().sum(-1).mean().clamp_min(1e-6)
            chamfer=(nearest(pred,cloud)+nearest(cloud,pred))/scale2
        return chamfer,visibility

def parameter_groups(model):
    groups={}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        family='geometry' if name.startswith('backbone.student_') else ('reconstruction' if name.startswith(('reconstruction.','ome.')) else 'understanding')
        wd=.05 if p.ndim>1 else 0.
        groups.setdefault((family,wd),[]).append(p)
    return [dict(params=p,weight_decay=wd,family=family,lr_scale=.1 if family=='geometry' else 1.) for (family,wd),p in groups.items()]
