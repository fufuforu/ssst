"""Exact pinned SAM inputs: baseline cache bytes,3090 frozen fallback for missing RGBs.

No online substitution or pixel tolerance. This avoids hardware-dependent SAM
thresholds changing the superpoint input when the training GPU changes.
"""
from pathlib import Path
from collections import OrderedDict
import os,json,io,fcntl,hashlib
import torch
from scripts.dual_stream_frozen_cache import rgb_key
from scripts.resilient_esam_cache import decode
from scripts.verified_runtime_stage import sha,copy_verified
from scripts.canonical_sam_integrity import verify_all_members,write_receipt

def install_caches(model,root,*,cfg):
    manifest_path=Path(os.environ.get('SSST_RUNTIME_CANONICAL_SAM_MANIFEST',cfg['canonical_sam_manifest']))
    if sha(manifest_path)!=cfg['canonical_sam_manifest_sha256']:raise ValueError('Canonical SAM manifest SHA differs')
    manifest=json.loads(manifest_path.read_text())
    assert manifest['status']=='PASSED' and manifest['SAM_identity']==model.sam_proposals.source_identity
    assert manifest['source_cache']==str(root)
    for key in ['dataset_snapshot_sha256','manifest_sha256','cohort_sha256']:assert manifest[key]==cfg[key]
    assert manifest['training_windows']==8337 and manifest['validation_windows']==1860
    assert manifest['existing_cache_bytes_unchanged'] and manifest['missing_inputs_frozen3090_repeat_exact']
    assert manifest['payload_readback_verified'], 'Unverified SAM payload bundle'
    digest=manifest['archive_sha256'];parent=Path('/dev/shm/mawb_canonical_sam_inputs');parent.mkdir(parents=True,exist_ok=True)
    archive=parent/(digest+'.tar')
    with (parent/(digest+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if archive.exists():
            if sha(archive)!=digest:raise ValueError('Staged canonical SAM archive SHA differs')
        else:
            copy_verified(manifest['archive_candidates'],archive,digest);archive.chmod(0o444)
        receipt=parent/(digest+'.'+cfg['canonical_sam_manifest_sha256']+'.validated.json')
        if receipt.exists():
            proof=json.loads(receipt.read_text())
            if not (proof.get('status')=='PASSED' and proof.get('archive_sha256')==digest and proof.get('manifest_sha256')==cfg['canonical_sam_manifest_sha256'] and proof.get('members_verified')==len(manifest['entries']) and proof.get('all_member_headers_and_payloads_verified')):
                raise ValueError('Canonical SAM validation receipt differs')
        else:
            proof=verify_all_members(archive,manifest)
            proof.update(archive_sha256=digest,manifest_sha256=cfg['canonical_sam_manifest_sha256'],node=os.uname().nodename)
            write_receipt(receipt,proof)
    counts=dict(sam_hits=0,sam_computed=0,omega_hits=0,calibration_hits=0,sam_cache_errors=0,sam_local_hits=0,sam_parity_verified=0,sam_online_determinism_verified=0,canonical_sam_verified=0)
    fd=os.open(archive,os.O_RDONLY);lru=OrderedDict()
    def frozen_sam(rgb):
        result=[]
        for scene in rgb:
            views=[]
            for view in scene:
                key=rgb_key(view)
                if key not in manifest['entries']:raise ValueError('RGB not covered by pinned canonical SAM inputs: '+key)
                if key in lru:lru.move_to_end(key);masks=lru[key];counts['sam_local_hits']+=1
                else:
                    entry=manifest['entries'][key];data=os.pread(fd,entry['size'],entry['offset'])
                    if len(data)!=entry['size'] or hashlib.sha256(data).hexdigest()!=entry['sha256']:raise ValueError('Canonical SAM member SHA differs: '+key)
                    masks=decode(torch.load(io.BytesIO(data),map_location='cpu',weights_only=True),*view.shape[-2:])
                    lru[key]=masks
                    if len(lru)>8:lru.popitem(last=False)
                    counts['sam_hits']+=1;counts['canonical_sam_verified']+=1
                views.append(masks)
            result.append(views)
        return result
    model.sam_proposals.forward=frozen_sam
    print(json.dumps(dict(event='CANONICAL_SAM_INPUTS_PINNED',rank=os.environ.get('RANK'),archive_sha256=digest,RGBs=len(manifest['entries']),all_members_validated_before_updates=proof['members_verified'],online_replacement=False,exact_member_hash_required=True)),flush=True)
    return counts
