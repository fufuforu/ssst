"""Read-only SAM acceleration: invalid cache entries fall back to the same frozen SAM.

Never change, delete, or publish shared cache entries. Errors from online SAM are
not caught. Tiny bounded per-process CPU LRU avoids repeated broken-path reads.
"""
from pathlib import Path
from collections import OrderedDict
import os,stat,json,pickle,errno,random,hashlib,io
from collections import Counter
import numpy as np
import torch
from scripts.dual_stream_frozen_cache import rgb_key


def decode(blob,height,width):
    if not isinstance(blob,list):raise ValueError('cache must be a proposal list')
    masks=[]
    for row in blob:
        if not isinstance(row,dict):raise ValueError('cache row must be a mapping')
        if row['height']!=height or row['width']!=width:raise ValueError('cache dimensions differ from RGB')
        bits=row['bits']
        if not torch.is_tensor(bits) or bits.dtype!=torch.uint8 or bits.device.type!='cpu' or bits.ndim!=1 or bits.numel()!=(height*width+7)//8:
            raise ValueError('invalid packed mask')
        mask=np.unpackbits(bits.numpy(),count=height*width).reshape(height,width).astype(bool)
        area=row['area']
        if isinstance(area,bool) or not isinstance(area,(int,np.integer)) or int(mask.sum())!=int(area):raise ValueError('mask area mismatch')
        masks.append(dict(mask=mask,area=int(area)))
    return masks


class PinnedCacheMismatch(RuntimeError):pass

def read_masks(path,height,width,expected_sha256=None):
    # O_NONBLOCK also avoids blocking if the shared filesystem exposes a FIFO.
    fd=os.open(path,os.O_RDONLY|os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):raise OSError(errno.EINVAL,'SAM cache is not a regular file',str(path))
        with os.fdopen(fd,'rb') as stream:
            fd=None
            payload=stream.read()
            if expected_sha256 is not None and hashlib.sha256(payload).hexdigest()!=expected_sha256:raise PinnedCacheMismatch('Pinned SAM cache content changed: '+str(path))
            blob=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True)
        return decode(blob,height,width)
    finally:
        if fd is not None:os.close(fd)


def same_masks(left,right):
    return len(left)==len(right) and all(a['area']==b['area'] and np.array_equal(a['mask'],b['mask']) for a,b in zip(left,right))


def compare_cache_online(cached,online,min_iou=.995,max_frame_disagreement=.001):
    """Validate sets independently of proposal order; keep cached masks unchanged.

    A small cross-device threshold difference is accepted only with a one-to-one
    match, IoU >= .995 for EVERY mask and XOR <= .001 of the input pixels for
    EVERY mask. Proposal count changes and small-object changes still fail.
    Online-vs-online determinism remains bitwise strict via same_masks().
    """
    report=dict(accepted=False,mode='rejected',cached_count=len(cached),online_count=len(online),min_iou=min_iou,max_frame_disagreement=max_frame_disagreement)
    if cached and any(row['mask'].shape!=cached[0]['mask'].shape for row in cached+online):return dict(report,reason='shape_changed')
    if same_masks(cached,online):return dict(report,accepted=True,mode='ordered_exact',matched_min_iou=1.,max_disagreement_pixels=0)
    if len(cached)!=len(online):return dict(report,reason='proposal_count_changed')
    def fingerprint(row):return hashlib.sha256(np.packbits(row['mask']).tobytes()).hexdigest()
    left=[fingerprint(row) for row in cached];right=[fingerprint(row) for row in online]
    if Counter(left)==Counter(right):return dict(report,accepted=True,mode='permutation_exact',matched_min_iou=1.,max_disagreement_pixels=0)
    remaining=Counter(right);li=[]
    for i,key in enumerate(left):
        if remaining[key]:remaining[key]-=1
        else:li.append(i)
    remaining=Counter(left);ri=[]
    for i,key in enumerate(right):
        if remaining[key]:remaining[key]-=1
        else:ri.append(i)
    assert len(li)==len(ri)
    overlaps=np.zeros((len(li),len(ri)),dtype=np.float64);xor=np.zeros_like(overlaps)
    for i,a in enumerate(li):
        for j,b in enumerate(ri):
            ma=cached[a]['mask'];mb=online[b]['mask']
            if ma.shape!=mb.shape:return dict(report,reason='shape_changed')
            union=np.logical_or(ma,mb).sum();overlaps[i,j]=np.logical_and(ma,mb).sum()/max(1,int(union));xor[i,j]=np.logical_xor(ma,mb).sum()/ma.size
    from scipy.optimize import linear_sum_assignment
    # Enforce both limits in the matching, rather than accepting a good mean IoU.
    good=(overlaps>=min_iou)&(xor<=max_frame_disagreement)
    a,b=linear_sum_assignment(np.where(good,1-overlaps,1e6+1-overlaps))
    accepted=bool(good[a,b].all())
    return dict(report,accepted=accepted,mode='bounded_cross_device_difference' if accepted else 'rejected',
        matched_min_iou=float(overlaps[a,b].min()),max_frame_disagreement_observed=float(xor[a,b].max()),
        max_disagreement_pixels=max(int(round(xor[i,j]*cached[li[i]]['mask'].size)) for i,j in zip(a,b)),
        exact_matches=len(cached)-len(li),canonical_cache_output_preserved=True)


def parity_record(model,key,report,cached,online):
    cfg=getattr(model,'_anchor_diagnostic_config',None)
    record=dict(event='SAM_CACHE_ONLINE_PARITY_AUDIT',rank=os.environ.get('RANK','0'),key=key,**report)
    print(json.dumps(record),flush=True)
    if cfg:
        folder=Path(cfg['run_root'])/'smoke';folder.mkdir(exist_ok=True)
        name='SAM_PARITY_'+key+'_rank'+os.environ.get('RANK','0')
        (folder/(name+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        if report['mode'] not in ('ordered_exact','permutation_exact'):
            torch.save(dict(cached=[np.packbits(row['mask']) for row in cached],online=[np.packbits(row['mask']) for row in online],report=record),folder/(name+'.pt'))

def install_caches(model,root):
    root=Path(root);sam=model.sam_proposals.forward
    config=getattr(model,'_anchor_diagnostic_config',{})
    manifest_path=config.get('sam_cache_manifest')
    pins={}
    if manifest_path:
        content=Path(manifest_path).read_bytes()
        if hashlib.sha256(content).hexdigest()!=config['sam_cache_manifest_sha256']:raise PinnedCacheMismatch('SAM cache manifest changed')
        manifest=json.loads(content);assert manifest['cache_root']==str(root)
        pins=manifest['entries']
    counts=dict(sam_hits=0,sam_computed=0,omega_hits=0,calibration_hits=0,sam_cache_errors=0,sam_local_hits=0,sam_parity_verified=0,sam_online_determinism_verified=0)
    lru=OrderedDict();smoke=bool(getattr(model,'_anchor_smoke',False));parity_done=False
    def compute(view):
        # Frozen SAM is deterministic. Preserve Python/NumPy/Torch RNGs so the
        # acceleration hit/miss/error cannot alter subsequent training randomness.
        py=random.getstate();np_state=np.random.get_state();cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state(view.device) if view.is_cuda else None
        try:return sam(view[None,None])[0][0]
        finally:
            random.setstate(py);np.random.set_state(np_state);torch.set_rng_state(cpu)
            if cuda is not None:torch.cuda.set_rng_state(cuda,view.device)
    def frozen_sam(rgb):
        nonlocal parity_done
        result=[]
        for scene in rgb:
            views=[]
            for view in scene:
                key=rgb_key(view);path=root/'esam'/key[:2]/(key+'.pt')
                if key in lru:
                    lru.move_to_end(key);masks=lru[key];counts['sam_local_hits']+=1
                else:
                    try:
                        if manifest_path and path.is_file() and key not in pins:raise PinnedCacheMismatch('New unpinned SAM cache entry: '+key)
                        masks=read_masks(path,*view.shape[-2:],expected_sha256=pins.get(key))
                    except (OSError,EOFError,RuntimeError,ValueError,TypeError,KeyError,AttributeError,IndexError,pickle.UnpicklingError) as error:
                        if isinstance(error,(torch.OutOfMemoryError,PinnedCacheMismatch)):raise
                        missing=isinstance(error,FileNotFoundError)
                        if not missing:
                            counts['sam_cache_errors']+=1
                            print(json.dumps(dict(event='SAM_CACHE_FALLBACK',rank=os.environ.get('RANK'),path=str(path),error=repr(error),action='same_frozen_SAM_online_no_shared_write')),flush=True)
                        masks=compute(view);counts['sam_computed']+=1
                        if smoke and counts['sam_online_determinism_verified']==0:
                            if not same_masks(masks,compute(view)):raise ValueError('Frozen SAM online repeat is not deterministic')
                            counts['sam_online_determinism_verified']=1
                    else:
                        counts['sam_hits']+=1
                        if smoke and not parity_done:
                            online=compute(view)
                            report=compare_cache_online(masks,online)
                            report['canonical_cache_sha256']=pins.get(key)
                            report['canonical_cache_authoritative']=key in pins
                            parity_record(model,key,report,masks,online)
                            if not report['accepted'] and key not in pins:raise ValueError('Frozen SAM cache/online geometry differs beyond conservative tolerance: '+json.dumps(report))
                            if not same_masks(online,compute(view)):raise ValueError('Frozen SAM online repeat is not deterministic')
                            counts['sam_online_determinism_verified']=1
                            counts['sam_parity_verified']+=int(report['accepted']);parity_done=True
                            counts['sam_cache_authoritative_verified']=counts.get('sam_cache_authoritative_verified',0)+int(key in pins)
                            counts['sam_online_difference_audited']=counts.get('sam_online_difference_audited',0)+int(not report['accepted'])
                            print(json.dumps(dict(event='SAM_CACHE_CANONICAL_INPUT_VERIFIED' if key in pins else 'SAM_CACHE_ONLINE_PARITY_PASSED',rank=os.environ.get('RANK'),key=key)),flush=True)
                    lru[key]=masks
                    if len(lru)>8:lru.popitem(last=False)
                views.append(masks)
            result.append(views)
        return result
    model.sam_proposals.forward=frozen_sam
    return counts
