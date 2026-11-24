"""Python3.8 stdlib-only bootstrap, embedded in Slurm's spooled script."""
import base64,fcntl,hashlib,json,os,shutil,subprocess,sys,tarfile,time
from pathlib import Path


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def local_fs(path):
    path=str(Path(path).resolve());best=('',None)
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        a,b=line.split(' - ',1);mount=a.split()[4].replace('\\040',' ')
        if (path==mount or path.startswith(mount.rstrip('/')+'/')) and len(mount)>len(best[0]):best=(mount,b.split()[0])
    if best[1] not in ('ext2','ext3','ext4','xfs','btrfs','zfs','tmpfs'):raise RuntimeError('Need node-local staging: '+str(best))
    return best[1]


def copy(source,dest,digest):
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file() and sha(dest)==digest:return
    for attempt in range(3):
        partial=dest.with_name(dest.name+'.partial')
        try:
            with open(source,'rb') as src,partial.open('wb') as out:shutil.copyfileobj(src,out,8*1024**2);out.flush();os.fsync(out.fileno())
            if sha(partial)!=digest:raise IOError('SHA mismatch: '+str(source))
            os.replace(partial,dest);return
        except OSError:
            if attempt==2:raise
            time.sleep(1)
        finally:
            if partial.exists():partial.unlink()


def extract(archive,dest):
    with tarfile.open(archive,'r:') as tar:
        for m in tar:
            if m.name.startswith('/') or '..' in Path(m.name).parts:raise ValueError('Unsafe archive member')
            # Archive is an authenticated snapshot of the user's own environment;
            # conda symlinks/hardlinks are preserved instead of changing packages.
            tar.extract(m,dest)


def main(cfg,mode):
    root=Path('/tmp/mawb_jobio_'+str(os.getuid()));root.mkdir(exist_ok=True)
    assert root.stat().st_uid==os.getuid() and not root.is_symlink();local_fs(root)
    envroot=root/('env_'+cfg['env_sha256'][:20]);lock=root/('env_'+cfg['env_sha256'][:20]+'.lock')
    with lock.open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if not (envroot/'READY.json').is_file():
            free=shutil.disk_usage(root).free
            if free<cfg['env_bytes']*2+40*1024**3:raise OSError('Insufficient node-local space for environment/checkpoints')
            archive=root/('env_'+cfg['env_sha256'][:20]+'.tar');copy(cfg['env_archive'],archive,cfg['env_sha256'])
            envroot.mkdir(exist_ok=True);extract(archive,envroot)
            env=dict(os.environ,PYTHONPATH='',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(envroot/'lib'))
            test="import sys,torch,numpy,scipy;from pathlib import Path;p=Path(sys.prefix).resolve();assert str(p).startswith('/tmp/mawb_jobio_');assert all(Path(m.__file__).resolve().is_relative_to(p) for m in [torch,numpy,scipy]);print('LOCAL_ENV_IMPORT_PASSED',sys.prefix,torch.__version__)"
            subprocess.run([str(envroot/'bin/python'),'-c',test],env=env,cwd=envroot,check=True)
            (envroot/'READY.json').write_text(json.dumps(dict(archive_sha256=cfg['env_sha256'],node=os.uname().nodename)))
    job=os.environ.get('SLURM_JOB_ID','cpu');run=root/(cfg['name']+'_'+mode+'_'+job)
    if run.exists():raise RuntimeError('Do not reuse a job attempt directory')
    run.mkdir();archive=run/'payload.tar';copy(cfg['payload'],archive,cfg['payload_sha256']);extract(archive,run);archive.unlink()
    # Shared identities stay in configs/checkpoints; verified local bytes are
    # selected at torch.load/digest boundaries, without changing frozen identity.
    mapping={};assets=root/'assets';assets.mkdir(exist_ok=True)
    for asset in cfg['assets']:
        if mode not in asset['modes']:continue
        dest=assets/asset['sha256']/Path(asset['source']).name
        copy(asset['source'],dest,asset['sha256'])
        if asset.get('packs_root') and not (dest.parent/'packs').exists():(dest.parent/'packs').symlink_to(asset['packs_root'],target_is_directory=True)
        mapping[asset['source']]=dict(local=str(dest),sha256=asset['sha256'])
    (run/'ASSET_MAP.json').write_text(json.dumps(mapping,indent=2))
    runtime=cfg.copy();runtime.update(local_root=str(run),mode=mode,environment=str(envroot),node=os.uname().nodename)
    (run/'BOOTSTRAP.json').write_text(json.dumps(runtime,indent=2))
    env=dict(os.environ,PATH=str(envroot/'bin')+':/usr/bin:/bin',PYTHONPATH=str(run/'source')+':'+str(run/'model_code'),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(envroot/'lib'),JOBIO_LOCAL_RUN=str(run),JOBIO_SHARED_RUN=cfg['shared_root'],JOBIO_ASSET_MAP=str(run/'ASSET_MAP.json'),SP_BASE_CODE=str(run/'model_code'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',RG_SUPERVISED='6,12',TMPDIR=str(run/'tmp'),TORCH_HOME=str(run/'torchhub'))
    for k in ['SSST_RUNTIME_CONFIG','SSST_RUNTIME_CONFIG_SHA256','SSST_LOCAL_CODE','SSST_RUNTIME_CODE_SHA','RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT']:env.pop(k,None)
    (run/'tmp').mkdir();(run/'torchhub/hub/checkpoints').mkdir(parents=True)
    for orig,record in mapping.items():
        if Path(orig).name=='gsplat_cuda.so':env['GSPLAT_PRECOMPILED_SO']=record['local']
        if Path(orig).name=='vgg16-397923af.pth':(run/'torchhub/hub/checkpoints/vgg16-397923af.pth').symlink_to(record['local'])
    print(json.dumps(dict(event='NODE_LOCAL_RUNTIME_READY',mode=mode,node=runtime['node'],local_root=str(run),shared_root=cfg['shared_root'])),flush=True)
    subprocess.run([str(envroot/'bin/python'),'-m','jobio.worker',str(run/'BOOTSTRAP.json')],env=env,cwd=run,check=True)
