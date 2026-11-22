"""Add the three comparison aliases to the existing 6006 service, retaining every alias."""
from pathlib import Path
import json,os,signal,subprocess,time,urllib.request

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'experiments/superpoint_token_reconstruction_20261121_v1'
DOC=Path(__file__).resolve().parent
config=json.loads((RUN/'tensorboard_comparison/CONFIGURATION.json').read_text())
aliases=config['aliases'];matches=[]
for file in Path('/proc').glob('[0-9]*/cmdline'):
    try:args=file.read_bytes().decode().rstrip('\0').split('\0')
    except (OSError,UnicodeError):continue
    if 'tensorboard.main' in args and '--port' in args and args[args.index('--port')+1]=='6006':matches.append((int(file.parent.name),args))
assert len(matches)==1,'Expected one existing TensorBoard 6006 service'
pid,args=matches[0];position=args.index('--logdir_spec')+1;existing=args[position].split(',')
added=[name+':'+path for name,path in aliases.items()]
for name,path in aliases.items():assert not any(entry.startswith(name+':') and entry!=name+':'+path for entry in existing)
record=dict(aliases=aliases,previous_pid=pid,previous_command=args.copy(),existing_aliases_preserved=len(existing),url='http://192.168.1.240:6006/#timeseries')
if any(entry not in existing for entry in added) or os.environ.get('SP_TB_FORCE_RESTART')=='1':
    args[position]=','.join(added+[entry for entry in existing if entry not in added])
    env={}
    for item in Path('/proc',str(pid),'environ').read_bytes().split(b'\0'):
        if item:
            key,value=item.split(b'=',1);env[os.fsdecode(key)]=os.fsdecode(value)
    guard=ROOT/'experiments/tensorboard_reload_repair_20261027_v1/boot';assert (guard/'sitecustomize.py').is_file()
    env['SSST_TB_RELOAD_GUARD']='1'
    if str(guard) not in env.get('PYTHONPATH','').split(':'):env['PYTHONPATH']=str(guard)+':/space/mawb/.tb_deps:'+env.get('PYTHONPATH','')
    cwd=Path(os.readlink(Path('/proc',str(pid),'cwd')))
    record['command']=args
    (DOC/'TENSORBOARD_REGISTRATION.json').write_text(json.dumps(record,indent=2)+'\n')
    os.kill(pid,signal.SIGTERM)
    subprocess.run(['tail','--pid='+str(pid),'-f','/dev/null'],timeout=20,check=True)
    with (DOC/'LOGS/tensorboard6006.log').open('ab') as log:
        process=subprocess.Popen(args,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    record['new_pid']=process.pid
else:record.update(new_pid=pid,command=args)
(DOC/'TENSORBOARD_REGISTRATION.json').write_text(json.dumps(record,indent=2)+'\n')
# Bounded web-service startup check, independent of any training-job monitoring.
deadline=time.monotonic()+40
while time.monotonic()<deadline:
    try:
        with urllib.request.urlopen('http://127.0.0.1:6006/data/environment',timeout=3) as reply:data=json.load(reply)
        assert all(entry in data['data_location'] for entry in added+existing)
        record.update(status='HTTP_CONFIGURATION_VERIFIED',all_existing_aliases_preserved=True)
        (DOC/'TENSORBOARD_REGISTRATION.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(dict(status=record['status'],added=list(aliases),preserved=len(existing),pid=record['new_pid'],url=record['url'])))
        break
    except (OSError,ValueError,AssertionError):time.sleep(1)
else:raise RuntimeError('TensorBoard configuration HTTP check timed out; do not start a duplicate server')
