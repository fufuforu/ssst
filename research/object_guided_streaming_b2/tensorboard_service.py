# SPDX-License-Identifier: Apache-2.0
"""Start an independent TensorBoard without changing user's existing :6006."""
import json,os,socket,subprocess,sys,time,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parent
record=root/'TENSORBOARD_SERVICE.json'
if record.exists():
    saved=json.loads(record.read_text())
    try:
        response=urllib.request.urlopen('http://127.0.0.1:'+str(saved['port'])+'/',timeout=5)
        if response.status==200:
            saved['HTTP_verified']=True;record.write_text(json.dumps(saved,indent=2)+'\n')
            print(json.dumps(saved,indent=2));sys.exit(0)
    except OSError:pass
    raise RuntimeError('Recorded TensorBoard is unavailable; inspect service before starting another')
port=None
for candidate in range(6008,6016):
    with socket.socket() as probe:
        try:probe.bind(('0.0.0.0',candidate));port=candidate;break
        except OSError:continue
if port is None:raise RuntimeError('No available TensorBoard port')
logdir=root/'tensorboard';logdir.mkdir(parents=True,exist_ok=True)
log=root/'logs/tensorboard_service.log';log.parent.mkdir(exist_ok=True)
with log.open('ab') as stream:
    env=dict(os.environ,PYTHONPATH='/space/mawb/.tb_deps:'+str(root),
        PYTHONNOUSERSITE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    process=subprocess.Popen([sys.executable,'-m','tensorboard.main','--logdir',str(logdir),
        '--host','0.0.0.0','--port',str(port),'--reload_interval','15','--load_fast=false'],
        cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
saved=dict(pid=process.pid,port=port,logdir=str(logdir),log=str(log),
    direct_url='http://192.168.1.240:'+str(port),forward_command='ssh -N -L '+str(port)+':127.0.0.1:'+str(port)+' mawb@192.168.1.240')
record.write_text(json.dumps(dict(saved,HTTP_verified=False),indent=2)+'\n')
for attempt in range(20):
    if process.poll() is not None:raise RuntimeError('TensorBoard exited; inspect '+str(log))
    try:
        response=urllib.request.urlopen('http://127.0.0.1:'+str(port)+'/',timeout=2)
        if response.status==200:
            saved['HTTP_verified']=True;record.write_text(json.dumps(saved,indent=2)+'\n')
            print(json.dumps(saved,indent=2));break
    except OSError:pass
    time.sleep(.5)
else:raise RuntimeError('TensorBoard did not answer within bounded startup check; inspect '+str(log))
