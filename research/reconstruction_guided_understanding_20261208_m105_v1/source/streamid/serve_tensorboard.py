"""Start one independent, local TensorBoard for the new experiment."""
import argparse,json,os,socket,subprocess,sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--logdir',required=True)
    args=parser.parse_args();root=Path(args.root);record=root/'TENSORBOARD_SERVICE.json'
    if record.exists():print(record.read_text());return
    logdir=Path(args.logdir);logdir.mkdir(parents=True,exist_ok=True)
    port=None
    for candidate in range(6120,6140):
        with socket.socket() as probe:
            try:probe.bind(('127.0.0.1',candidate));port=candidate;break
            except OSError:continue
    if port is None:raise RuntimeError('No free TensorBoard port')
    log=root/'tensorboard_service.log'
    with log.open('ab') as stream:
        env=dict(os.environ,PYTHONPATH='/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/.tb_deps',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        process=subprocess.Popen([sys.executable,'-m','tensorboard.main','--logdir',str(logdir),
            '--host','127.0.0.1','--port',str(port),'--reload_interval','15','--load_fast=false'],
            cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    result=dict(pid=process.pid,port=port,logdir=str(logdir),log=str(log),
        local_url=f'http://127.0.0.1:{port}',HTTP_verified=False)
    record.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
