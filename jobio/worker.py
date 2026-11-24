"""Execute only staged code; outputs stay local until verified publication."""
import json,os,subprocess,sys,traceback
from pathlib import Path
from jobio.publish import copy_verified,sync


def replace_paths(value,old,new,base_old,base_new):
    if isinstance(value,dict):return {k:replace_paths(v,old,new,base_old,base_new) for k,v in value.items()}
    if isinstance(value,list):return [replace_paths(v,old,new,base_old,base_new) for v in value]
    if isinstance(value,str):return value.replace(old,new).replace(base_old,base_new)
    return value


def main():
    boot=json.loads(Path(sys.argv[1]).read_text());run=Path(boot['local_root']);shared=Path(boot['shared_root']);mode=boot['mode'];python=sys.executable
    mapping=json.loads((run/'ASSET_MAP.json').read_text())
    for arm in ['B1','B1_disabled']:
        path=run/arm/'configuration.json'
        if not path.exists():continue
        cfg=replace_paths(json.loads(path.read_text()),str(shared),str(run),boot['base_code'],str(run/'model_code'))
        for key in ['adaptation_receipt','sam_cache_manifest','cohort','dataset_snapshot_manifest']:
            if cfg.get(key) in mapping:cfg[key]=mapping[cfg[key]]['local']
        # Config path changes only; original asset identities and all model/
        # optimizer/sampler settings remain exactly the archived ones.
        path.write_text(json.dumps(cfg,indent=2))
    cfg=json.loads((run/'B1/configuration.json').read_text())
    logs=run/'runtime_logs';logs.mkdir(exist_ok=True)
    # For later stages, fetch the preceding stage's verified artifacts. The
    # source checkpoint/optimizer is never overwritten by this operation.
    if mode not in ['smoke','train']:
        for rel in ['B1/train','B1/smoke','B1/siu3r','B1_disabled/siu3r','reports']:
            source=shared/rel
            if source.exists():
                for p in source.rglob('*'):
                    if p.is_file() and p.name!='checkpoint_latest.pt' and '.partial' not in p.name and '.tmp.' not in p.name:copy_verified(p,run/p.relative_to(shared))
    if mode=='train' and boot['kind']=='rcgg':
        for rel in ['B1/smoke','B1/pilot']:
            for p in (shared/rel).rglob('*'):
                if p.is_file():copy_verified(p,run/p.relative_to(shared))
        copy_verified(shared/'B1/PILOT_GATE.json',run/'B1/PILOT_GATE.json')
    stage=run/'siu3r_protocol';arm='B1_disabled' if mode.startswith('disabled_') else 'B1'
    if mode in ['smoke','train']:
        workers=boot['world_size'];command=[python,'-m','torch.distributed.run','--standalone','--nproc_per_node='+str(workers),'-m','jobio.rank','--run-root',str(run/'B1')]
        if mode=='smoke':
            # Original smoke + independent32-step pilot; no weights reused.
            commands=[command+['--smoke'],command+['--pilot'],[python,'-m','stagea.pilot_gate','--arm',str(run/'B1')]]
        else:commands=[command]
    elif mode.endswith('export') or mode.endswith('score'):
        action='export' if mode.endswith('export') else 'score'
        commands=[[python,str(stage/'siu3r_protocol.py'),'--run',str(run),'--stage',action,'--arm',arm,'--source',str(stage)]]
    else:commands=[[python,'-m','rcgg.report' if boot['kind']=='rcgg' else 'stagea_next.report','--run',str(run)]]
    env=dict(os.environ);env['MPLCONFIGDIR']=str(run/'tmp/mpl')
    reference=cfg['io_reference_manifest'];env['JOBIO_REFERENCE_MANIFEST']=mapping.get(reference,{}).get('local',reference)
    if mode in ['smoke','train','export','disabled_export']:
        snapshot=[python,str(run/'model_code/scripts/scannet_data_snapshot.py'),'--manifest',cfg['dataset_snapshot_manifest'],'--sha256',cfg['dataset_snapshot_sha256'],'--splits','train','val','--']
        commands=[snapshot+c for c in commands]
    error=None
    try:
        with (logs/(mode+'.log')).open('wb') as log:
            for command in commands:subprocess.run(command,env=env,cwd=run,stdout=log,stderr=subprocess.STDOUT,check=True)
    except BaseException as exc:
        error=exc;(logs/'FAILED.json').write_text(json.dumps(dict(mode=mode,error=repr(exc),node=os.uname().nodename,local_root=str(run)),indent=2))
    try:sync(run,shared)
    except BaseException:
        print('PUBLICATION_FAILED; local artifacts retained at '+str(run),flush=True);raise
    if error is not None:raise error
    if mode=='smoke' and boot['kind']=='rcgg':
        # Uses shared immutable scripts; all GPU/renderer/pilot gates passed
        # and were published before the formal job chain can be submitted.
        subprocess.run([python,'-m','jobio.submit','--root',boot['control_root'],'--release-rcgg'],check=True)
    print(json.dumps(dict(status='STAGE_COMPLETE_AND_PUBLISHED',mode=mode,local_root=str(run))),flush=True)

if __name__=='__main__':main()
