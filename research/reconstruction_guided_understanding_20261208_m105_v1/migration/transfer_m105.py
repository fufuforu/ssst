from pathlib import Path
import subprocess,json,shutil,time,os
R=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1')
assert R.resolve()==R
M=R/'migration';A=R/'assets';M.mkdir(exist_ok=True);A.mkdir(exist_ok=True)
ssh='ssh -o BatchMode=yes -o ClearAllForwardings=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=yes'
for name in ['INVENTORY.json','rsync_files.txt']:
 subprocess.run(['rsync','-a','-e',ssh,'mawb@192.168.1.240:/space/mawb/ugo_migration_105_20261208/'+name,str(M/name)],check=True)
inventory=json.loads((M/'INVENTORY.json').read_text());available=shutil.disk_usage(R).free
assert available>inventory['logical_bytes']+100*1024**3,(available,inventory['logical_bytes'])
assert not (M/'TRANSFER_COMPLETE.json').exists(),'Do not repeat completed transfer'
command=['rsync','-a','--partial','--info=progress2,stats2','--no-inc-recursive','--files-from='+str(M/'rsync_files.txt'),'-e',ssh,'mawb@192.168.1.240:/',str(A)+'/']
start=time.time()
(M/'TRANSFER_STARTED.json').write_text(json.dumps(dict(started=time.time(),source='192.168.1.240',logical_bytes=inventory['logical_bytes'],files=inventory['files'],command=command),indent=2))
with (M/'transfer.log').open('w') as log:
 result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
if result.returncode:raise RuntimeError('rsync failed; preserve partial files for resume')
missing=[];size_mismatch=[];mtime_mismatch=[]
for row in inventory['entries']:
 p=A/row['path'].lstrip('/')
 if not p.exists() and not p.is_symlink():missing.append(str(p));continue
 st=p.lstat()
 if st.st_size!=row['size']:size_mismatch.append(str(p))
 if st.st_mtime_ns!=row['mtime_ns']:mtime_mismatch.append(dict(path=str(p),old=row['mtime_ns'],new=st.st_mtime_ns))
receipt=dict(passed=not missing and not size_mismatch and not mtime_mismatch,seconds=time.time()-start,files=inventory['files'],logical_bytes=inventory['logical_bytes'],missing=missing,size_mismatch=size_mismatch,mtime_mismatch=mtime_mismatch)
(M/'TRANSFER_COMPLETE.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt,indent=2),flush=True)
assert receipt['passed']
