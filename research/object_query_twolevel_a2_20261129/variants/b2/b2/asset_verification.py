"""Cache full asset digests against file identity; serialize concurrent readers."""
import fcntl,hashlib,json,os,time
from pathlib import Path


def canonical_path(path):
    value=str(Path(path).resolve())
    if value=='/datapool' or value.startswith('/datapool/'):
        value='/space'+value[len('/datapool'):]
    return value


def fingerprint(path):
    s=path.stat()
    # st_dev is mount-local and differs across login/compute nodes on LeoFS.
    return dict(path=canonical_path(path),inode=s.st_ino,
                size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)


def cached_sha(path,cache=None):
    path=Path(path).resolve()
    cache=Path(cache or Path(__file__).resolve().parents[1]/'asset_verification')
    cache.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(canonical_path(path).encode()).hexdigest()
    record=cache/(key+'.json')
    def hit():
        if record.exists():
            saved=json.loads(record.read_text())
            if saved['fingerprint']==fingerprint(path):
                print(json.dumps(dict(event='asset_hash_cache_hit',path=str(path),rank=os.getenv('RANK'))),flush=True)
                return saved['sha256']
        return None
    value=hit()
    if value is not None:return value
    # LeoFS flock can time out even for small files. Only serialize ranks on
    # this host; simultaneous hosts can safely publish identical atomic hashes.
    locks=Path('/tmp')/f'mawb_tokenscene_assetlocks_{os.getuid()}'
    locks.mkdir(mode=0o700,exist_ok=True)
    if locks.stat().st_uid!=os.getuid():raise RuntimeError('Asset lock ownership mismatch')
    with (locks/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        value=hit()
        if value is not None:return value
        before=fingerprint(path)
        print(json.dumps(dict(event='asset_hash_start',path=str(path),bytes=before['size'])),flush=True)
        start=time.monotonic();digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
        if fingerprint(path)!=before:raise RuntimeError('Asset changed during verification: '+str(path))
        saved=dict(fingerprint=before,sha256=digest.hexdigest(),seconds=time.monotonic()-start)
        temp=record.with_suffix(f'.{os.uname().nodename}.{os.getpid()}.tmp')
        temp.write_text(json.dumps(saved,indent=2)+'\n');temp.replace(record)
        print(json.dumps(dict(event='asset_hash_done',**saved)),flush=True)
        return saved['sha256']


def install():
    from scripts import verified_runtime_stage
    verified_runtime_stage.sha=cached_sha
