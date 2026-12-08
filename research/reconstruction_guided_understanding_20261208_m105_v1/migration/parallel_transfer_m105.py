from pathlib import Path
import os,signal,subprocess,json,time,concurrent.futures,hashlib
R=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1');M=R/'migration';A=R/'assets'
inventory=json.loads((M/'INVENTORY.json').read_text())
assert not (M/'TRANSFER_COMPLETE.json').exists()
# Replace only this migration's serialized transfer process, keeping all partial data.
ps=subprocess.run(['ps','-u','mawb','-o','pid=,ppid=,args='],capture_output=True,text=True,check=True).stdout
rows=[]
for line in ps.splitlines():
 fields=line.strip().split(None,2)
 if len(fields)==3:rows.append((int(fields[0]),int(fields[1]),fields[2]))
roots=[pid for pid,ppid,args in rows if args.endswith('python3 migration/transfer_m105.py')]
assert len(roots)<=1,roots
stopped=[]
if roots:
 tree=set(roots)
 for _ in range(8):tree.update(pid for pid,ppid,args in rows if ppid in tree)
 for pid,ppid,args in reversed(rows):
  if pid in tree:
   try:os.kill(pid,signal.SIGTERM);stopped.append(dict(pid=pid,args=args))
   except ProcessLookupError:pass
env_prefix='space/mawb/streamvggt_2view_adapt_a2sam2048_20261202_v1/runtime/environment/'
files=[x['path'].lstrip('/') for x in inventory['entries'] if not x['path'].lstrip('/').startswith(env_prefix)]
parts=[[] for _ in range(8)]
for path in files:parts[int(hashlib.sha256(path.encode()).hexdigest()[:8],16)%8].append(path)
ssh='ssh -o BatchMode=yes -o ClearAllForwardings=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=yes'
start=time.time()
def transfer(i):
 listfile=M/f'files_{i}.txt';listfile.write_text(''.join(path+'\n' for path in parts[i]))
 command=['rsync','-a','--partial','--info=progress2,stats2','--files-from='+str(listfile),'-e',ssh,'mawb@192.168.1.240:/',str(A)+'/']
 with (M/f'transfer_{i}.log').open('w') as log:r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
 print('TRANSFER_PART',i,'EXIT',r.returncode,flush=True);return r.returncode
(M/'PARALLEL_TRANSFER_STARTED.json').write_text(json.dumps(dict(workers=8,stopped_only_own_migration_processes=stopped,retained_partial_files=True,environment_already_copied=True,started_unix=time.time()),indent=2))
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:codes=list(pool.map(transfer,range(8)))
assert all(c==0 for c in codes),codes
missing=[];size=[];mtime=[]
for row in inventory['entries']:
 p=A/row['path'].lstrip('/')
 if not p.exists() and not p.is_symlink():missing.append(str(p));continue
 st=p.lstat()
 if st.st_size!=row['size']:size.append(str(p))
 if st.st_mtime_ns!=row['mtime_ns']:mtime.append(dict(path=str(p),old=row['mtime_ns'],new=st.st_mtime_ns))
receipt=dict(passed=not missing and not size and not mtime,workers=8,seconds=time.time()-start,files=inventory['files'],logical_bytes=inventory['logical_bytes'],missing=missing,size_mismatch=size,mtime_mismatch=mtime)
(M/'TRANSFER_COMPLETE.json').write_text(json.dumps(receipt,indent=2));print('TRANSFER_VERIFIED',receipt['passed'],len(missing),len(size),len(mtime),flush=True);assert receipt['passed']
