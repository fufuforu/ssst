"""Loss-only identity ledger. Never passed to decoder, projection or runtime."""
import torch
from torch.nn import functional as F
from .losses import gt_objects,_frame_loss

class SupervisionLedger:
    def __init__(self):self.bindings={}
    def bind_new_commits(self,support,row):
        # Only the first accepted, support-labelled observation establishes a
        # state's target. Unknown histories remain ignored, never relabelled
        # from an arbitrary current predicted match.
        for query,word in support.get('committed_query_ids',{}).items():
            if word in self.bindings:continue
            raw=int(row['matched_ids'][query])
            if raw>0:self.bindings[word]=raw

def supervised_frame(classes,masks,semantic,instance,c,query_valid,support,ledger):
    """P1a unique track/discovery targets; P1b unique persistent readout targets.

    Current A2 support is computed separately and never moved to a history slot.
    A target's past existence alone does not block rediscovery: coverage needs
    an actually observed historical row with correct current mask/class.
    """
    baseline_support={k:support[k] for k in ('source_indices','source_superpoint_ids','num_superpoints','stuff_indices','query_indices')}
    layout_valid=torch.arange(len(classes),device=classes.device)<(max(support['stuff_indices'])+1)
    baseline=_frame_loss(classes,masks,semantic,instance,c,layout_valid,baseline_support)
    gt=baseline['gt'];device=classes.device;q=len(classes);nh=len(support['persistent_ids'])
    thing=layout_valid.clone();thing[list(support['stuff_indices'])]=False
    ignored=torch.zeros_like(thing);ignored[:nh]=True
    targets={};covered=set();hist_by_gt={};duplicates=[]
    gt_col={int(raw):i for i,raw in enumerate(gt['ids'].tolist()) if i>=2}
    with torch.no_grad():
        for index,word in enumerate(support['persistent_ids']):
            raw=ledger.bindings.get(int(word))
            if raw not in gt_col:continue  # invisible and unknown != No Object
            if not bool(support['observed_states'][index]):continue
            col=gt_col[raw];ignored[index]=False
            hist_by_gt.setdefault(raw,[]).append(index)
        for raw,indices in hist_by_gt.items():
            # One supervised persistent identity per GT, including fragmented
            # predicted states. Losing visible rows are explicit duplicates.
            ranked=sorted(indices,key=lambda i:(-float(support['association_confidence'][i]),i))
            winner=ranked[0];targets[winner]=gt_col[raw];duplicates.extend(ranked[1:])
            pm=masks[winner]>=.5;ym=gt['masks'][gt_col[raw]].bool();v=gt['valid']
            iou=((pm&ym)&v).sum()/((pm|ym)&v).sum().clamp_min(1)
            good=bool(support['observed_states'][winner]) and float(iou)>=.5 and int(classes[winner].argmax())==int(gt['classes'][gt_col[raw]])
            if good:covered.add(raw)
        # Discoveries are unique at the persistent layer. All support-positive
        # observations still receive many-to-one supervision in P1b's auxiliary
        # observation branch below.
        candidates={}
        for query,col in zip(baseline['positive_queries'].tolist(),baseline['positive_gt_columns'].tolist()):
            raw=int(gt['ids'][col])
            if raw in covered:duplicates.append(query);continue
            if support['supervision_mode'].endswith('b') and not bool(query_valid[query]):
                ignored[query]=True;continue
            candidates.setdefault(raw,[]).append((query,col))
        for raw,rows in candidates.items():
            # Support purity remains the assignment basis. Mask quality only
            # breaks same-GT discovery competition; never affects routing.
            def quality(pair):
                i,k=pair;p=masks[i].detach()>=.5;y=gt['masks'][k].bool();v=gt['valid']
                return float(((p&y)&v).sum()/((p|y)&v).sum().clamp_min(1))
            competitors=rows+[(i,gt_col[raw]) for i in hist_by_gt.get(raw,[]) if i in targets]
            competitors=sorted(competitors,key=lambda x:(-quality(x),x[0]))
            for i,_ in competitors:targets.pop(i,None)
            targets[competitors[0][0]]=competitors[0][1]
            duplicates.extend(i for i,_ in competitors[1:])
            # A history record losing to a better recovery readout retains its
            # identity/existence. It is not trained as No Object for that loss.
            for i,_ in competitors[1:]:
                if i<nh:ignored[i]=True
        if support['supervision_mode'].endswith('b'):
            obs=torch.tensor(support['observation_indices'],device=device,dtype=torch.long)
            ignored[obs[~query_valid[obs]]]=True
    qi=torch.tensor(sorted(targets),device=device,dtype=torch.long)
    ki=torch.tensor([targets[i] for i in sorted(targets)],device=device,dtype=torch.long)
    # Semantic existence is independent of which branch submits this frame.
    # Keep the unique identity assignment above for ID and teacher-forced scene
    # channels. Every source-supported current readout retains its A2 class and
    # mask target, including duplicates and observations covered by history.
    # No history/GT-dependent No Object target is imposed on a context-free
    # current readout. Unsupported current queries remain ordinary negatives.
    semantic_targets=dict(targets)
    if support['supervision_mode']=='P1b':
        semantic_targets.update(zip(baseline['positive_queries'].tolist(),baseline['positive_gt_columns'].tolist()))
    semantic_qi=torch.tensor(sorted(semantic_targets),device=device,dtype=torch.long)
    semantic_ki=torch.tensor([semantic_targets[i] for i in sorted(semantic_targets)],device=device,dtype=torch.long)
    labels=torch.full((q,),20,device=device,dtype=torch.long);labels[semantic_qi]=gt['classes'][semantic_ki]
    stuff=support['stuff_indices'];labels[list(stuff)]=torch.arange(2,device=device)
    matched=torch.zeros(q,device=device,dtype=torch.long);matched[qi]=gt['ids'][ki]
    negative=thing&(~ignored);negative[semantic_qi]=False
    zero=classes.sum()*0+masks.sum()*0
    def instance_mean(x):
        _,inverse=torch.unique(semantic_ki,sorted=True,return_inverse=True)
        if not len(semantic_ki):return zero
        sums=x.new_zeros(int(inverse.max())+1).index_add(0,inverse,x)
        return (sums/torch.bincount(inverse).to(x.dtype)).mean()
    ce=tb=td=sb=sd=zero
    if gt['valid'].any():
        per=F.cross_entropy(classes[:,2:].float(),(labels-2).clamp_min(0),reduction='none')
        groups=len(semantic_ki.unique());pos=instance_mean(per[semantic_qi])*groups if len(semantic_qi) else zero
        neg=.1*per[negative].mean() if negative.any() else zero
        ce=(pos+neg)/max(groups+(.1 if negative.any() else 0),1e-6)
        flat=masks.flatten(1)[:,gt['valid'].flatten()].float().clamp(1e-6,1-1e-6)
        truth=gt['masks'].flatten(1)[:,gt['valid'].flatten()]
        if len(semantic_qi):
            p,y=flat[semantic_qi],truth[semantic_ki]
            tb=instance_mean(F.binary_cross_entropy(p,y,reduction='none').mean(-1))
            td=instance_mean(1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1))
        p,y=flat[list(stuff)],truth[:2];sb=F.binary_cross_entropy(p,y)
        sd=(1-(2*(p*y).sum(-1)+1)/(p.sum(-1)+y.sum(-1)+1)).mean()
    result=dict(classification=ce,mask_bce=tb+sb,mask_dice=td+sd,thing_bce=tb,thing_dice=td,stuff_bce=sb,stuff_dice=sd,
        matched_ids=matched,thing_valid=matched>0,labels=labels,rows=torch.cat((qi,torch.tensor(stuff,device=device))),
        cols=torch.cat((ki,torch.arange(2,device=device))),gt=gt,positive_queries=qi,positive_gt_columns=ki,
        unsupported_GT_count=baseline['unsupported_GT_count'],thing_query=thing,ignored_history=ignored[:nh],
        semantic_positive_queries=semantic_qi,semantic_positive_gt_columns=semantic_ki,
        duplicate_supervision_queries=sorted(set(duplicates)),ledger=dict(ledger.bindings),observation_targets=baseline)
    # Birth binding follows raw A2 support for a committed observation, even if
    # competition makes it a loss negative. It does not relabel existing states.
    ledger.bind_new_commits(support,baseline)
    return result
