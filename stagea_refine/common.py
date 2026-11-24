from pathlib import Path
import os,json,hashlib,csv
ROOT=Path(os.environ.get('A2_REFINE_REPO',Path(__file__).resolve().parents[1]))
RUN=Path(os.environ.get('A2_REFINE_RUN',ROOT/'experiments/a2_understanding_refine_once_20261124_v1'))
ORIGINAL=ROOT/'experiments/stage_a_20261123_v1/A2'
BASE=ROOT/'experiments/stage_a2_next_20261124_v1/baseline256_fresh4'
CHECKPOINT=ORIGINAL/'B1/train/checkpoint_final_live.pt'
CHECKPOINT_SHA='2eb83d98a12779bd763a99d632043f92f09c1d79c929cd8ad7211b90aba530fe'
PYTHON='/space/mawb/anaconda3/envs/tokengs/bin/python'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def csvwrite(p,rows):
 with Path(p).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
