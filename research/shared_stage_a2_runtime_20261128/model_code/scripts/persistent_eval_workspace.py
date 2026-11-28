"""Explicit persistent evaluation directory. Never falls back to temporary space."""
from pathlib import Path
import json,os,shutil
MIN_BYTES=24*1024**3
MIN_INODES=150000

def probe_workspace(parent):
 parent=Path(parent)
 if not parent.is_absolute():raise ValueError('Workspace must be an explicit absolute path')
 parent=parent.resolve()
 for forbidden in ('/tmp','/var/tmp','/dev/shm','/run'):
  if parent==Path(forbidden) or Path(forbidden) in parent.parents:raise ValueError('Temporary/memory workspace forbidden: '+str(parent))
 parent.mkdir(parents=True,exist_ok=True)
 stat=os.statvfs(parent);free=shutil.disk_usage(parent).free
 record=dict(path=str(parent),free_bytes=free,free_inodes=stat.f_favail,total_inodes=stat.f_files,inode_capacity_reported=stat.f_files>0,required_bytes=MIN_BYTES,required_inodes=MIN_INODES,node=os.uname().nodename)
 if free<=MIN_BYTES:raise OSError('Persistent workspace needs24GiB free: '+json.dumps(record))
 # LeoFS reports zero total/free inodes: capacity is unknown rather than zero.
 if stat.f_files>0 and stat.f_favail<=MIN_INODES:raise OSError('Insufficient persistent workspace inodes: '+json.dumps(record))
 probe=parent/('READ_WRITE_PROBE_'+str(os.getpid()))
 data=b'D persistent evaluation write/read/fsync contract'
 with probe.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
 assert probe.read_bytes()==data;probe.unlink()
 record['read_write_fsync_verified']=True
 return record

def workspace_root(cfg,stage):
 assert cfg['evaluation_workspace_policy']=='explicit_persistent_directory_no_cleanup'
 assert stage in ('export','score')
 value=cfg['evaluation_workspace_root']
 if not isinstance(value,str) or not value:raise ValueError('An explicit persistent evaluation workspace is required')
 record=probe_workspace(value)
 job=os.environ.get('SLURM_JOB_ID','cpu_'+str(os.getpid()))
 if not job.replace('_','').isalnum():raise ValueError('Invalid job id')
 path=Path(record['path'])/(stage+'_'+job)
 path.mkdir(exist_ok=False)
 (path/'WORKSPACE_IDENTITY.json').write_text(json.dumps(dict(**record,stage=stage,job_id=job,run_root=cfg['run_root'],retained=True),indent=2)+'\n')
 print(json.dumps(dict(event='PERSISTENT_WORKSPACE_SELECTED',workspace=str(path),**record)),flush=True)
 return path
