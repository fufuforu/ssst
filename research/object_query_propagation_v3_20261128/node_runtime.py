"""Stage a verified runtime on local disk; persist all research outputs remotely."""
import argparse,fcntl,hashlib,json,os,shutil,subprocess,tarfile,time
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def stage(root):
    start=time.monotonic()
    archive=root/'runtime/portable/environment.tar'
    expected=(root/'runtime/portable/environment.sha256').read_text().split()[0]
    required=archive.stat().st_size*2.2+2*1024**3
    candidates=[Path('/tmp'),Path('/dev/shm')]
    disks=[p for p in candidates if p.is_dir() and shutil.disk_usage(p).free>=required]
    if not disks:raise RuntimeError('Insufficient node-local runtime disk or shared memory')
    parent=disks[0]/f'mawb_tokenscene_runtime_{os.getuid()}_{expected[:16]}'
    parent.mkdir(mode=0o700,exist_ok=True)
    if parent.stat().st_uid!=os.getuid():raise RuntimeError('Runtime directory ownership mismatch')
    with (parent/'staging.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        receipt=parent/'READY.json'
        runtime=parent/'environment'
        if receipt.exists():
            assert json.loads(receipt.read_text())['sha256']==expected
            return runtime
        if shutil.disk_usage(parent).free<archive.stat().st_size*2.2+2*1024**3:
            raise RuntimeError('Insufficient local runtime staging disk')
        local=parent/'environment.tar'
        print(json.dumps(dict(event='local_runtime_copy',source=str(archive),destination=str(local))),flush=True)
        with archive.open('rb') as source,local.open('wb') as target:
            shutil.copyfileobj(source,target,8*1024*1024)
        if sha(local)!=expected:raise RuntimeError('Runtime archive SHA mismatch')
        with tarfile.open(local) as tf:
            for member in tf:
                p=Path(member.name)
                if p.is_absolute() or '..' in p.parts:raise RuntimeError('Unsafe archive member')
        runtime.mkdir(exist_ok=True)
        subprocess.run(['tar','-xf',str(local),'-C',str(runtime)],check=True)
        record=dict(status='PASSED',sha256=expected,node=os.uname().nodename,
                    runtime=str(runtime),seconds=time.monotonic()-start)
        receipt.write_text(json.dumps(record,indent=2)+'\n')
        local.unlink()
        print(json.dumps(dict(event='local_runtime_ready',**record)),flush=True)
        return runtime


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('command',nargs=argparse.REMAINDER);args=parser.parse_args()
    runtime=stage(args.root)
    env=dict(os.environ,PYTHONHOME=str(runtime),PATH=str(runtime/'bin')+':/usr/bin:/bin',
             LD_LIBRARY_PATH=str(runtime/'lib'),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
             PYTHONSAFEPATH='1',TORCHINDUCTOR_COMPILE_THREADS='1')
    local_paths=[runtime/'lib/python3.11',runtime/'lib/python3.11/lib-dynload',
                 runtime/'lib/python3.11/site-packages']
    env['PYTHONPATH']=':'.join(map(str,local_paths))+':'+os.environ.get('PYTHONPATH',str(args.root))
    # sys.executable inherited by torchrun workers and conditional formal launcher.
    command=args.command
    if command and command[0]=='--':command=command[1:]
    if not command:raise ValueError('Missing runtime command')
    os.execve(str(runtime/'bin/python'),[str(runtime/'bin/python'),*command],env)


if __name__=='__main__':main()
