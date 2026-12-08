"""Authorized narrow cleanup. Preserve independent B0c + every B0c recovery state."""
from pathlib import Path
import json,hashlib,subprocess,os
import torch
from common import ROOT,write,sha
RIA=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/ria_20261207_retry1')
assert json.loads((RIA/'run/TRAIN_COMPLETE.json').read_text())['status']=='COMPLETED'
assert json.loads((RIA/'evaluation/run/COMPLETE.json').read_text())['status']=='COMPLETED'
assert json.loads((RIA/'validation/RESULT_REVIEW.json').read_text())['passed']
assert sha(ROOT/'reference/B0c.pt')==sha(RIA/'checkpoints/B0c.pt')
# Verify standalone model schema using the original ExplicitIdentity, CPU only.
from streamid.config import Config
from streamid.explicit_identity import ExplicitIdentity
c=Config();idhead=ExplicitIdentity(c,torch.nn.Sequential(torch.nn.LayerNorm(c.object_dim),torch.nn.Linear(c.object_dim,c.id_feature_dim)).state_dict())
state=torch.load(RIA/'checkpoints/B0c.pt',map_location='cpu',weights_only=False)
idhead.load_state_dict(state['head'],strict=True)
assert state['variant']=='B0c' and state['step']==4172
jobs=subprocess.run(['squeue','-u','mawb','-h','-o','%i|%j|%Z|%o'],capture_output=True,text=True,check=True).stdout
assert str(RIA) not in jobs and '/ria_20261207_v1' not in jobs,'Active job uses RIA root'
# Check live job scripts for references before deletion; no retokenization changes.
for line in jobs.splitlines():
 parts=line.split('|');script=Path(parts[-1])
 if script.is_file():
  text=script.read_text(errors='replace')
  assert not any(str(RIA/name) in text for name in ['checkpoints/B1.pt','checkpoints/B2.pt','checkpoints/B3.pt','run/resume_']),script
receipt=ROOT/'cleanup/RIA_CLEANUP.json'
assert not receipt.exists(),'Cleanup already performed; inspect receipt'
exports=[];delete=[]
def equal(a,b):
 if torch.is_tensor(a):return torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 if hasattr(a,'shape'):return bool((a==b).all())
 return a==b
for p in sorted((RIA/'run').glob('resume_*_rank*.pt')):
 assert p.resolve().parent== (RIA/'run').resolve() and not p.is_symlink()
 ck=torch.load(p,map_location='cpu',weights_only=False)
 assert set(ck['heads'])==set(['B0c','B1','B2','B3']) and set(ck['optimizers'])==set(ck['heads'])
 out=dict(ck,heads={'B0c':ck['heads']['B0c']},optimizers={'B0c':ck['optimizers']['B0c']})
 dest=RIA/'run/B0c_recovery'/p.name;dest.parent.mkdir(exist_ok=True)
 assert not dest.exists();torch.save(out,dest)
 loaded=torch.load(dest,map_location='cpu',weights_only=False);assert equal(out,loaded)
 exports.append(dict(original=str(p),preserved=str(dest),step=ck['step'],sha256=sha(dest),bytes=dest.stat().st_size,full_B0c_optimizer_RNG_verified=True))
 delete.append((p,'joint recovery, all B0c state exported and verified'))
 del ck,out,loaded
for v in ['B1','B2','B3']:
 p=RIA/'checkpoints'/f'{v}.pt'
 assert p.is_file() and sha(p)==json.loads((RIA/'run/TRAIN_COMPLETE.json').read_text())['checkpoints'][v]
 delete.append((p,v+' discontinued final head'))
 folder=RIA/'evaluation/run/predictions'/v
 assert not folder.is_symlink()
 for p in sorted(folder.rglob('*')):
  if not p.is_file():continue
  assert p.suffix=='.npz' and p.parent.name in ['online','final_scene'] and not p.is_symlink()
  delete.append((p,v+' per-window predicted labels; aggregate and traces retained'))
items=[]
for p,reason in delete:
 resolved=p.resolve();assert os.path.commonpath([str(resolved),str(RIA.resolve())])==str(RIA.resolve())
 st=p.stat();items.append(dict(path=str(p),reason=reason,logical_bytes=st.st_size,allocated_bytes=st.st_blocks*512,sha256=sha(p)))
plan=dict(status='PLANNED',B0c_final=str(RIA/'checkpoints/B0c.pt'),B0c_copied=str(ROOT/'reference/B0c.pt'),B0c_sha256=sha(ROOT/'reference/B0c.pt'),active_jobs_snapshot=jobs,B0c_exports=exports,files=items)
write(ROOT/'cleanup/RIA_CLEANUP_PLAN.json',plan)
for p,_ in delete:p.unlink()
assert all(not Path(x['path']).exists() for x in items)
write(receipt,dict(plan,status='COMPLETED',deleted_files=len(items),freed_allocated_bytes=sum(x['allocated_bytes'] for x in items),deleted_logical_bytes=sum(x['logical_bytes'] for x in items),exported_B0c_bytes=sum(x['bytes'] for x in exports),net_logical_bytes_released=sum(x['logical_bytes'] for x in items)-sum(x['bytes'] for x in exports),retained=['B0 base89557 and89567','B0c final and CPU load dependencies','B0c optimizer/RNG recovery exports','B0/B0c per-window predictions','All RIA traces and per-window JSON','Final summaries, reports, source, protocols, validations','Shared environment/model/data','All Retokenization directories'],notes='Original RIA review verified hashes before authorized deletions. Original joint resume cannot be resumed as four-arm training; B0c recovery is preserved explicitly.'))
write(RIA/'CLEANUP_20261208.json',dict(receipt=str(receipt),B0c_final=str(RIA/'checkpoints/B0c.pt'),B0c_recovery=str(RIA/'run/B0c_recovery'),removed_variants=['B1','B2','B3'],trace_and_reports_retained=True))
print('CLEANUP_COMPLETED',len(items),'NET_BYTES',sum(x['logical_bytes'] for x in items)-sum(x['bytes'] for x in exports))
