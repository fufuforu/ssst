"""Atomic verified publication. Training always retains its node-local copy."""
import hashlib,json,os,shutil,sys,uuid
from pathlib import Path


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def copy_verified(source,dest):
    source=Path(source);dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name('.'+dest.name+'.'+uuid.uuid4().hex+'.partial')
    try:
        h=hashlib.sha256()
        # Open the inode before copying; later atomic checkpoint replacement
        # cannot mix bytes from two optimizer states.
        with source.open('rb') as src,tmp.open('xb') as out:
            left=os.fstat(src.fileno()).st_size
            while left:
                block=src.read(min(left,8*1024**2))
                if not block:raise OSError('Unexpected source EOF')
                out.write(block);h.update(block);left-=len(block)
            out.flush();os.fsync(out.fileno())
        digest=h.hexdigest()
        if sha(tmp)!=digest:raise OSError('Published readback mismatch')
        os.replace(tmp,dest)
        return dict(sha256=digest,bytes=dest.stat().st_size)
    finally:
        if tmp.exists():tmp.unlink()


def sync(local,shared):
    local=Path(local);shared=Path(shared);files=[]
    for rel in ['B1/train','B1/smoke','B1/pilot','B1/siu3r','B1_disabled/siu3r','reports','runtime_logs']:
        folder=local/rel
        if folder.exists():files.extend(p for p in folder.rglob('*') if p.is_file() and '.tmp.' not in p.name and '.partial' not in p.name)
    # Completion receipts are the last published files, after checkpoints/data.
    files.sort(key=lambda p:('COMPLETE' in p.name or p.name=='SMOKE_PASSED.json',str(p)))
    receipts={}
    for p in files:receipts[str(p.relative_to(local))]=copy_verified(p,shared/p.relative_to(local))
    for p in [local/'COMPLETE.json',local/'B1/PILOT_GATE.json']:
        if p.is_file():receipts[str(p.relative_to(local))]=copy_verified(p,shared/p.relative_to(local))
    dest=shared/'IO_PUBLICATION.json';tmp=local/'IO_PUBLICATION.json'
    tmp.write_text(json.dumps(dict(status='VERIFIED',node=os.uname().nodename,local_root=str(local),files=receipts),indent=2))
    copy_verified(tmp,dest)
    return receipts


if __name__=='__main__':sync(sys.argv[1],sys.argv[2])
