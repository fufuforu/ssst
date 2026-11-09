import hashlib,json,os
from pathlib import Path
BASE=Path(__file__).resolve().parent
ARTIFACT=Path('/space/blocks/mawb_instok_a_SH1_officialFoV_eval_20261108_v2_pathfix')
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def verify():
    pins=read(BASE/'PINS.json')
    for p,d in pins['files'].items():assert sha(BASE/p)==d,p
    for p,d in pins['external'].items():assert sha(p)==d,p
    return pins
