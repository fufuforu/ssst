"""Recover A2 window coverage on full SIU3R files, four Context + four Target."""
import collections,concurrent.futures,hashlib,json,math,time
from pathlib import Path
import numpy as np
from PIL import Image
BASE=Path('/space/mawb/ssst/group_plus/object_locus_panoptic_full1201_8gpu/manifest.json')
OLD=Path('/space/mawb/object_tracking_baselinecoverage_1024_20261128/sequence_manifest.json')
ROOT=Path('/space/mawb/streamvggt_motip_v1_20261129/formal_a2coverage_fresh_v1')
SOURCE=Path('/space/mawb/SIU3R/data/scannet')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda:stream.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def scene_task(task):
    split,scene,windows,previous=task;directory=SOURCE/split/scene
    audit_path=Path('/space/mawb/object_tracking_baselinecoverage_1024_20261128/data_audit')/f'{split}_{scene}.json'
    old_audit=json.loads(audit_path.read_text()) if audit_path.exists() else {'files':{}}
    cache={};files={};bad={};records=[];excluded=[];seen=set()
    suffixes=[('color','jpg'),('depth','png'),('panoptic','png'),('extrinsic','txt')]
    try:
        k=np.loadtxt(directory/'intrinsic.txt');k=k[:3,:3]
        if k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0:raise ValueError('invalid K')
        available=sorted(int(p.stem) for p in (directory/'color').glob('*.jpg'))
        if not available:raise ValueError('no RGB frames')
    except Exception as e:
        return dict(records=[],excluded=[dict(scene=scene,split=split,source_index=i,reason=str(e)) for i,_ in windows])
    def frame(fid):
        if fid in cache:return True
        if fid in bad:return False
        paths=[directory/folder/f'{fid}.{suffix}' for folder,suffix in suffixes]
        try:
            stats=[p.stat() for p in paths]
            known=True
            for p,s in zip(paths,stats):
                item=old_audit['files'].get(str(p.relative_to(directory)))
                if not item or s.st_size!=item['size'] or s.st_mtime_ns!=item['mtime_ns']:known=False
            if not known:
                with Image.open(paths[0]) as im:
                    if im.size!=(256,256):raise ValueError('RGB shape')
                    im.convert('RGB').load()
                with Image.open(paths[1]) as im:depth=np.asarray(im).astype(float)
                with Image.open(paths[2]) as im:packed=np.asarray(im).astype(np.int64)
                if packed.ndim==3:packed=packed[...,0]+256*packed[...,1]+65536*packed[...,2]
                sem=packed//1000-1
                if depth.shape!=(256,256) or packed.shape!=(256,256):raise ValueError('depth/label shape')
                if np.mean(np.isfinite(depth)&(depth>0))<.2:raise ValueError('depth valid fraction below20%')
                if np.mean((sem>=0)&(sem<20))<.2:raise ValueError('semantic valid fraction below20%')
                pose=np.loadtxt(paths[3])
                if pose.shape!=(4,4) or not np.isfinite(pose).all():raise ValueError('invalid pose')
                if not np.allclose(pose[3],[0,0,0,1],atol=1e-4) or not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=.02):raise ValueError('nonrigid pose')
            cache[fid]=paths;return True
        except Exception as e:bad[fid]=str(e);return False
    def nearest(value,exclude,lo,hi):
        candidates=[f for f in available if lo<=f<=hi and f not in exclude]
        for f in sorted(candidates,key=lambda f:(abs(f-value),f))[:64]:
            if frame(f):return f
        return None
    for index,window in windows:
        a,b=sorted(window['context']);span=max(16,b-a)
        if not frame(a) or not frame(b):
            excluded.append(dict(scene=scene,split=split,source_index=index,reason='original_A2_anchor_invalid',details={f:bad.get(f) for f in [a,b] if f in bad}));continue
        old=previous.get(index);found=None
        attempts=[]
        if old:attempts.append((list(old['context']),list(old['target']),True))
        # Retry excluded old windows too, without replacing the two A2 anchors.
        for ratios in [(-1.,-.5),(.33,.66),(-.5,.5),(.5,1.5)]:
            context=[a,b]
            for ratio in ratios:
                f=nearest(a+ratio*span,set(context),a-span,b+span//2)
                if f is not None:context.append(f)
            if len(context)==4:attempts.append((sorted(context),[],False))
        for context,target,reused in attempts:
            if not all(frame(f) for f in context+target):continue
            context=sorted(context);target=list(target)
            if not target:
                for j in range(3):
                    f=nearest((context[j]+context[j+1])/2,set(context+target),context[j]+1,context[j+1]-1)
                    if f is None:break
                    target.append(f)
            if len(target)!=3:continue
            # A fourth independent novel view, preferentially within final interval.
            f=None
            for value in [context[2]+.25*(context[3]-context[2]),context[2]+.75*(context[3]-context[2]),(context[0]+context[-1])/2]:
                f=nearest(value,set(context+target),context[0]+1,context[-1]-1)
                if f is not None:break
            if f is None:continue
            target=sorted(target+[f]);key=tuple(context+target)
            if len(set(key))!=8 or key in seen:continue
            found=dict(scene=scene,split=split,context=context,target=target,scene_root=str(directory),
                baseline_source_index=index,baseline_context=[a,b],retained_previous_four_contexts=reused,
                geometry_policy='no overlap/novelty hard threshold; full final-scene supervision',
                data_audit=str(ROOT/'data_audit'/f'{split}_{scene}.json'))
            seen.add(key);break
        if found:records.append(found)
        else:excluded.append(dict(scene=scene,split=split,source_index=index,reason='no_unique_valid_four_context_four_target_sequence'))
    used={f for r in records for f in r['context']+r['target']}
    for f in used:
        for p in cache[f]:
            s=p.stat();relative=str(p.relative_to(directory));old=old_audit['files'].get(relative)
            digest=old['sha256'] if old and s.st_size==old['size'] and s.st_mtime_ns==old['mtime_ns'] else sha(p)
            files[relative]=dict(size=s.st_size,mtime_ns=s.st_mtime_ns,sha256=digest)
    p=directory/'intrinsic.txt';s=p.stat();files['intrinsic.txt']=dict(size=s.st_size,mtime_ns=s.st_mtime_ns,sha256=sha(p))
    (ROOT/'data_audit'/f'{split}_{scene}.json').write_text(json.dumps(dict(root=str(directory),scene=scene,split=split,files=files,bad_candidate_frames=bad),indent=2)+'\n')
    return dict(records=records,excluded=excluded)


def main():
    ROOT.mkdir(exist_ok=True);(ROOT/'data_audit').mkdir(exist_ok=True)
    assert not (ROOT/'sequence_manifest.json').exists(),'Refuse overwrite of completed manifest'
    assert sha(BASE)=='87e3cde298569c4e7735cf75ee596868eadf01e9a6a95438c6be51e42f55a523'
    baseline=json.loads(BASE.read_text());old=json.loads(OLD.read_text());groups=collections.defaultdict(list);prev=collections.defaultdict(dict)
    for i,w in enumerate(baseline['windows']):groups[('train',w['scene'])].append((i,w))
    for r in old['records']:
        key=(r['split'],r['scene']);i=r['baseline_source_index'];prev[key][i]=r
        if r['split']=='val':groups[key].append((i,dict(context=r['baseline_context'])))
    tasks=[(split,scene,rows,prev[(split,scene)]) for (split,scene),rows in sorted(groups.items())]
    records=[];excluded=[];start=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as pool:
        for i,result in enumerate(pool.map(scene_task,tasks)):
            records.extend(result['records']);excluded.extend(result['excluded'])
            if i%100==0:print(json.dumps(dict(scenes=i+1,total_scenes=len(tasks),accepted=len(records),excluded=len(excluded),seconds=time.monotonic()-start)),flush=True)
    train=[r for r in records if r['split']=='train'];val=[r for r in records if r['split']=='val']
    ts={r['scene'] for r in train};vs={r['scene'] for r in val};assert not ts&vs
    assert len(train)+sum(r['split']=='train' for r in excluded)==8337
    manifest=dict(schema=3,baseline_manifest=str(BASE),baseline_manifest_sha256=sha(BASE),baseline_windows=8337,
        records=records,excluded=excluded,train_samples=len(train),val_samples=len(val),train_scenes=sorted(ts),val_scenes=sorted(vs),
        updates_per_epoch=math.ceil(len(train)/8),total_updates=4*math.ceil(len(train)/8),
        sampling='A2 anchors retained, full SIU3R files, four Context plus four distinct Target; no sparse-pack restriction',
        retention=len(train)/8337,construction_seconds=time.monotonic()-start)
    (ROOT/'sequence_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (ROOT/'DATA_PROTOCOL.json').write_text(json.dumps(dict(manifest=str(ROOT/'sequence_manifest.json'),sha256=sha(ROOT/'sequence_manifest.json'),train_records=len(train),val_records=len(val),generation_fields=['inputs.images']),indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['records','excluded','train_scenes','val_scenes']},indent=2),flush=True)


if __name__=='__main__':main()
