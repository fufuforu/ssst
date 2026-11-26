# SPDX-License-Identifier: Apache-2.0
"""Supervision is separate from generation. No GT association enters step()."""
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


def ssim(x,y):
    mu=F.avg_pool2d(x,3,1,1);nu=F.avg_pool2d(y,3,1,1)
    vx=F.avg_pool2d(x*x,3,1,1)-mu*mu;vy=F.avg_pool2d(y*y,3,1,1)-nu*nu
    cov=F.avg_pool2d(x*y,3,1,1)-mu*nu
    return (1-((2*mu*nu+.01**2)*(2*cov+.03**2)/((mu*mu+nu*nu+.01**2)*(vx+vy+.03**2))).mean())/2


def dice(p,y):return 1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1)


def supervised_contrastive(embeddings,labels,temperature=.1):
    if len(embeddings)<2:return embeddings.sum()*0
    normalized=F.normalize(embeddings.float(),dim=-1)
    logits=normalized@normalized.T/temperature
    eye=torch.eye(len(labels),device=labels.device,dtype=torch.bool)
    positive=(labels[:,None]==labels[None])&~eye&(labels[:,None]>0)
    valid=positive.any(-1)
    if not valid.any():return embeddings.sum()*0
    logprob=logits-logits.masked_fill(eye,-1e4).logsumexp(-1,keepdim=True)
    return (-(logprob*positive).sum(-1)/positive.sum(-1).clamp_min(1))[valid].mean()


def sequence_loss(model,outputs,batch,perceptual=None):
    truth=batch['supervision'];device=outputs[0]['gaussians'].device
    total=outputs[0]['gaussians'].sum()*0;metrics={};previous_gt={};identity=[];identity_gt=[]
    n=model.c.max_object_queries
    for t,pred in enumerate(outputs):
        indices=list(range(t+1))+list(range(4,8))
        cameras=truth['c2w'][indices][None];k=truth['intrinsics'][indices][None]
        render=model.render(pred,cameras,k)
        rgb=render['images_pred'].clamp(0,1);target=truth['rgb'][indices][None]
        # Per-image PSNR averaged over each scope. Target RGB is supervision
        # only; identical four independent Target views at all prefix steps.
        with torch.no_grad():
            per_view_psnr=-10*(rgb.float()-target.float()).square().flatten(2).mean(-1).clamp_min(1e-12).log10()
            context_psnr=float(per_view_psnr[:,:t+1].mean())
            target_psnr=float(per_view_psnr[:,t+1:].mean())
        l1=(rgb-target).abs().mean();struct=ssim(rgb.flatten(0,1),target.flatten(0,1))
        lp=perceptual(rgb.flatten(0,1)*2-1,target.flatten(0,1)*2-1).mean() if perceptual is not None else l1*0
        dep=truth['depth_m'][indices][None];prediction=render['depths_pred']/model.c.units_per_meter
        valid=torch.isfinite(dep)&(dep>0)&torch.isfinite(prediction)
        depth=(prediction[valid]-dep[valid]).abs().mean() if valid.any() else l1*0
        pose=pred['c2w'];gt_pose=truth['c2w'][t:t+1]
        rotation=(pose[:,:3,:3]-gt_pose[:,:3,:3]).square().mean()
        translation=F.smooth_l1_loss(pose[:,:3,3]/.15,gt_pose[:,:3,3]/.15)
        g=pred['gaussians'];opacity=F.relu(.01-g[...,3]).mean()
        scales=F.relu(g[...,4:7]-.075).square().mean()
        rec=l1+.2*struct+.05*lp+.1*depth+.1*rotation+.1*translation+.01*(opacity+scales)
        # Seen object set uses observed prefix only, never future context labels.
        observed_sem=truth['semantic'][:t+1];observed_inst=truth['instance'][:t+1]
        seen=torch.unique(observed_inst[(observed_sem>=2)&(observed_sem<20)&(observed_inst>0)])
        sem=truth['semantic'][indices];inst=truth['instance'][indices]
        valid_sem=(sem<20)&((sem<2)|torch.isin(inst,seen))
        regions=render['region_mass'][0]
        object_masks=[];classes=[]
        for iid in seen:
            seen_pixels=(observed_inst==iid)&(observed_sem>=2)&(observed_sem<20)
            classes.append(torch.mode(observed_sem[seen_pixels]).values-2)
            object_masks.append(((inst==iid)&valid_sem).float())
        classes=torch.stack(classes) if classes else torch.empty(0,dtype=torch.long,device=device)
        gt=torch.stack(object_masks) if object_masks else regions.new_empty((0,*regions.shape[:1],*regions.shape[-2:]))
        flat=regions[:,:n].permute(1,0,2,3).flatten(1)
        valid_flat=valid_sem.flatten();flat=flat[:,valid_flat].clamp(1e-6,1-1e-6)
        target_flat=gt.flatten(1)[:,valid_flat]
        qids=kids=torch.empty(0,device=device,dtype=torch.long)
        if len(seen) and valid_flat.any():
            with torch.no_grad():
                bce=-torch.log1p(-flat).mean(-1,keepdim=True)-(flat.log()-torch.log1p(-flat))@target_flat.T/max(1,flat.shape[1])
                cost=2*-pred['p_class'][0,:,classes]+5*bce+5*(1-(2*flat@target_flat.T+1)/(flat.sum(-1,keepdim=True)+target_flat.sum(-1)[None]+1))
                row,col=linear_sum_assignment(cost.detach().cpu().numpy())
                qids=torch.as_tensor(row,device=device);kids=torch.as_tensor(col,device=device)
        labels=torch.full((n,),18,device=device,dtype=torch.long)
        labels[qids]=classes[kids]
        weights=pred['class_logits'].new_ones(19);weights[18]=.1
        classification=F.cross_entropy(pred['class_logits'][0],labels,weight=weights)
        masks=classification*0
        if len(qids) and flat.shape[1]:
            masks=F.binary_cross_entropy(flat[qids],target_flat[kids])+dice(flat[qids],target_flat[kids]).mean()
        semantic_scores=render['semantic_scores'][0].permute(0,2,3,1)[valid_sem]
        semantic_loss=F.nll_loss(semantic_scores.clamp_min(1e-6).log(),sem[valid_sem]) if valid_sem.any() else classification*0
        # Stuff is learned even if no active thing slots were born.
        stuff=classification*0
        for cls in (0,1):
            p=regions[:,n+cls][valid_sem].clamp(1e-6,1-1e-6);y=(sem[valid_sem]==cls).float()
            if len(p):stuff=stuff+F.binary_cross_entropy(p,y)+dice(p[None],y[None]).mean()
        current_inst=truth['instance'][t];current_sem=truth['semantic'][t]
        candidate_gt=[]
        for original_index in pred['candidate_mask_indices']:
            mask=pred['candidate_masks'][original_index].to(device).bool()
            values=current_inst[mask&(current_sem>=2)&(current_sem<20)&(current_inst>0)]
            candidate_gt.append(int(torch.mode(values).values) if len(values) else 0)
        assoc=classification*0;birth=classification*0
        if candidate_gt:
            target_birth=[];target_association=[]
            for iid in candidate_gt:
                slots=[slot for slot,old_iid in previous_gt.items() if old_iid==iid and iid>0]
                target_association.append(slots[0] if slots else n)
                target_birth.append(float(iid>0 and not slots))
            scores=torch.cat((pred['association_logits'][0],pred['birth_logits'][0,:,None]),-1)
            positive=torch.tensor([iid>0 for iid in candidate_gt],device=device)
            if positive.any():assoc=F.cross_entropy(scores[positive],torch.tensor(target_association,device=device)[positive])
            birth=F.binary_cross_entropy_with_logits(pred['birth_logits'][0],torch.tensor(target_birth,device=device))
            identity.append(pred['candidate_identity'][0]);identity_gt.extend(candidate_gt)
        previous_gt={int(q):int(seen[j]) for q,j in zip(qids,kids) if pred['active_mask'][0,q]}
        under=.1*(2*classification+5*masks+2*stuff+semantic_loss)+.1*(assoc+birth)
        total=total+(rec+under)/len(outputs)
        metrics[f'step{t+1}']=dict(psnr_context=context_psnr,psnr_target=target_psnr,
            l1=float(l1.detach()),ssim_loss=float(struct.detach()),lpips=float(lp.detach()),
            depth=float(depth.detach()),pose_rotation=float(rotation.detach()),pose_translation=float(translation.detach()),
            class_loss=float(classification.detach()),mask_loss=float(masks.detach()),semantic_loss=float(semantic_loss.detach()),
            association=float(assoc.detach()),birth=float(birth.detach()),seen_objects=len(seen),
            tokens=pred['num_tokens'],gaussians=g.shape[1],active_objects=int(pred['active_mask'].sum()))
    contrast=supervised_contrastive(torch.cat(identity) if identity else g.new_empty(0,model.c.identity_dim),
                                   torch.tensor(identity_gt,device=device))
    total=total+.05*contrast
    metrics.update(loss=float(total.detach()),identity_contrastive=float(contrast.detach()))
    return total,metrics
