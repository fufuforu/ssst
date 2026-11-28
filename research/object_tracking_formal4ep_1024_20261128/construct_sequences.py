"""Baseline-anchored, geometry-audited sequences from full processed ScanNet."""
import argparse,collections,concurrent.futures,hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
from PIL import Image

SOURCE=Path('/space/mawb/SIU3R/data/scannet')
BASELINE=Path('/space/mawb/ssst/group_plus/object_locus_panoptic_full1201_8gpu/manifest.json')
OLD=Path('/space/mawb/object_tracking_v2_1024_knownk_20261127/sequence_manifest.json')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def coverage(frame,history,k,tolerance):
    """Fraction of sampled valid current-depth surface supported by history."""
    world=frame['world'];covered=np.zeros(len(world),dtype=bool)
    for past in history:
        camera=past['camera'];local=(world-camera[:3,3])@camera[:3,:3]
        z=local[:,2];uv=local[:,:2]/np.maximum(z[:,None],1e-8)
        uv=uv*np.array([k[0,0],k[1,1]])+np.array([k[0,2],k[1,2]])
        h,w=past['depth'].shape;x=uv[:,0].astype(np.int64);y=uv[:,1].astype(np.int64)
        inside=(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        d=past['depth'][y.clip(0,h-1),x.clip(0,w-1)]
        covered|=inside&(d>0)&(np.abs(d-z)<=tolerance)
    return float(covered.mean()) if len(covered) else 0.


def audit_scene(task):
    split,scene,windows,policy,out=task;directory=SOURCE/split/scene
    cache={};bad={};used=set();records=[];rejected=[]
    try:
        frames=sorted(int(p.stem) for p in (directory/'color').glob('*.jpg'))
        if not frames:raise ValueError('no RGB files')
        k=np.loadtxt(directory/'intrinsic.txt').astype(np.float64)
        if k.shape==(4,4):k=k[:3,:3]
        if k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0:raise ValueError('invalid K')
    except Exception as error:
        return dict(records=[],rejected=[dict(scene=scene,split=split,source_index=i,reason=str(error)) for i,_ in windows])
    def frame(fid):
        if fid in cache:return cache[fid]
        if fid in bad:raise ValueError(bad[fid])
        try:
            paths=[directory/'color'/f'{fid}.jpg',directory/'depth'/f'{fid}.png',
                   directory/'panoptic'/f'{fid}.png',directory/'extrinsic'/f'{fid}.txt']
            with Image.open(paths[0]) as im:
                if im.size!=(256,256):raise ValueError('RGB size mismatch')
                im.convert('RGB').load()
            with Image.open(paths[1]) as im:depth=np.asarray(im).astype(np.float64)/1000
            with Image.open(paths[2]) as im:packed=np.asarray(im).astype(np.int64)
            if packed.ndim==3:packed=packed[...,0]+256*packed[...,1]+65536*packed[...,2]
            semantic=packed//1000-1
            if depth.shape!=(256,256) or packed.shape!=(256,256):raise ValueError('label size mismatch')
            if np.mean(np.isfinite(depth)&(depth>0))<policy['min_valid_depth_fraction']:raise ValueError('insufficient valid depth')
            if np.mean((semantic>=0)&(semantic<20))<policy['min_valid_semantic_fraction']:raise ValueError('insufficient semantic labels')
            camera=np.loadtxt(paths[3]).astype(np.float64)
            if camera.shape!=(4,4) or not np.isfinite(camera).all():raise ValueError('invalid camera')
            if not np.allclose(camera[3],[0,0,0,1],atol=1e-4) or not np.allclose(camera[:3,:3].T@camera[:3,:3],np.eye(3),atol=.02):raise ValueError('invalid rigid pose')
            stride=policy['projection_stride'];y,x=np.mgrid[0:256:stride,0:256:stride]
            z=depth[y,x];valid=(z>0)&np.isfinite(z)
            local=np.stack(((x+.5-k[0,2])/k[0,0]*z,(y+.5-k[1,2])/k[1,1]*z,z),-1)[valid]
            result=dict(depth=depth,camera=camera,world=local@camera[:3,:3].T+camera[:3,3],paths=paths)
            cache[fid]=result;return result
        except Exception as error:
            bad[fid]=str(error);raise ValueError(str(error))
    def nearest(value,lo=None,hi=None):
        ids=np.searchsorted(frames,value);choices=frames[max(0,ids-2):min(len(frames),ids+3)]
        choices=[f for f in choices if (lo is None or f>lo) and (hi is None or f<hi)]
        for f in sorted(choices,key=lambda f:(abs(f-value),f)):
            try:frame(f);return f
            except ValueError:pass
        return None
    pair_cache={};union_cache={}
    def cov(current,previous):
        key=(current,tuple(previous))
        if key not in union_cache:union_cache[key]=coverage(frame(current),[frame(i) for i in previous],k,policy['depth_tolerance_m'])
        return union_cache[key]
    seen_sequences=set()
    for index,window in windows:
        a,b=sorted(window['context']);span=max(8,b-a)
        try:frame(a);frame(b)
        except ValueError as error:
            rejected.append(dict(scene=scene,split=split,source_index=index,reason='baseline_anchor_invalid:'+str(error)));continue
        choices={a,b}
        for ratio in policy['candidate_offsets']:
            f=nearest(a+span*ratio)
            if f is not None:choices.add(f)
        options=[]
        for extra in itertools.combinations(sorted(choices-{a,b}),2):
            contexts=sorted([a,b,*extra])
            overlap=[];novel=[];valid=True
            for j in range(1,4):
                o=cov(contexts[j],[contexts[j-1]]);gain=1-cov(contexts[j],contexts[:j])
                overlap.append(o);novel.append(gain)
            if not valid:continue
            # Prefer measurable expansion with overlap, not maximum camera jump.
            score=sum(min(g,.4) for g in novel)+.1*sum(overlap)-1e-6*(contexts[-1]-contexts[0])
            score-=sum(max(0.,policy['context_overlap_min']-o) for o in overlap)
            options.append((score,contexts,overlap,novel))
        found=None
        for _,contexts,overlap,novel in sorted(options,key=lambda x:(-x[0],x[1])):
            targets=[];target_overlap=[]
            for j in range(3):
                best=None
                for ratio in policy['target_fractions']:
                    f=nearest(contexts[j]+ratio*(contexts[j+1]-contexts[j]),contexts[j],contexts[j+1])
                    if f is None:continue
                    value=cov(f,contexts[:j+2])
                    if best is None or value>best[1]:best=(f,value)
                if best is None:break
                targets.append(best[0]);target_overlap.append(best[1])
            key=tuple(contexts+targets)
            if len(targets)==3 and key not in seen_sequences:
                found=dict(scene=scene,split=split,context=contexts,target=targets,
                    scene_root=str(directory),baseline_source_index=index,baseline_context=[a,b],
                    context_overlap=overlap,context_novel_fraction=novel,target_overlap=target_overlap,
                    novel_eligible=[v>=policy['target_prefix_overlap_min'] for v in target_overlap],
                    geometry_policy='soft-preference-depth-support-v2')
                seen_sequences.add(key);break
        if found is None:
            rejected.append(dict(scene=scene,split=split,source_index=index,
                reason='no_unique_seven_frame_sequence_with_valid_files',candidate_context_sequences=len(options)))
        else:records.append(found);used.update(found['context']+found['target'])
    files={}
    for fid in sorted(used):
        for path in frame(fid)['paths']:
            s=path.stat();files[str(path.relative_to(directory))]=dict(sha256=sha(path),size=s.st_size,mtime_ns=s.st_mtime_ns)
    path=directory/'intrinsic.txt';s=path.stat()
    files['intrinsic.txt']=dict(sha256=sha(path),size=s.st_size,mtime_ns=s.st_mtime_ns)
    snapshot=Path(out)/'data_audit'/f'{split}_{scene}.json'
    snapshot.parent.mkdir(exist_ok=True,parents=True)
    snapshot.write_text(json.dumps(dict(scene=scene,split=split,root=str(directory),files=files,
        records=records,rejected=rejected,bad_candidate_frames=bad),indent=2)+'\n')
    for record in records:record['data_audit']=str(snapshot)
    return dict(records=records,rejected=rejected)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--limit-scenes',type=int,default=0);a=parser.parse_args()
    policy=json.loads((a.root/'sequence_policy.json').read_text())
    baseline=json.loads(BASELINE.read_text());windows=baseline.get('expanded_train_windows') or baseline.get('train_windows') or baseline['windows']
    assert len(windows)==8337
    groups=collections.defaultdict(list)
    for index,w in enumerate(windows):groups[('train',w['scene'])].append((index,w))
    old=json.loads(OLD.read_text())
    for index,w in enumerate(old['records']):
        if w['split']=='val':groups[('val',w['scene'])].append((index,dict(context=[w['context'][0],w['context'][-1]])))
    tasks=[(split,scene,rows,policy,str(a.root)) for (split,scene),rows in sorted(groups.items())]
    if a.limit_scenes:tasks=tasks[:a.limit_scenes]
    records=[];rejected=[];start=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=policy['workers']) as pool:
        for i,result in enumerate(pool.map(audit_scene,tasks)):
            records.extend(result['records']);rejected.extend(result['rejected'])
            if i%25==0:print(json.dumps(dict(scenes=i+1,total=len(tasks),accepted=len(records),rejected=len(rejected),seconds=time.monotonic()-start)),flush=True)
    train=[r for r in records if r['split']=='train'];val=[r for r in records if r['split']=='val']
    train_scenes=sorted({r['scene'] for r in train});val_scenes=sorted({r['scene'] for r in val})
    assert not set(train_scenes)&set(val_scenes)
    result=dict(schema=2,baseline_manifest=str(BASELINE),baseline_manifest_sha256=sha(BASELINE),
        baseline_training_windows=8337,baseline_train_scenes=len({w['scene'] for w in windows}),
        policy=policy,records=records,excluded=rejected,train_samples=len(train),val_samples=len(val),
        train_scenes=train_scenes,val_scenes=val_scenes,baseline_train_window_retention=len(train)/8337,
        epochs=4,global_batch=8,updates_per_epoch=math.ceil(len(train)/8),total_updates=4*math.ceil(len(train)/8),
        construction_seconds=time.monotonic()-start,partial=bool(a.limit_scenes))
    name='PILOT_MANIFEST.json' if a.limit_scenes else 'sequence_manifest.json'
    (a.root/name).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['records','excluded','train_scenes','val_scenes']},indent=2),flush=True)


if __name__=='__main__':main()
