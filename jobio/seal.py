"""Seal archive pins into scheduler-spooled stdlib bootstraps."""
import ast,base64,json,subprocess
from pathlib import Path
from jobio.prepare import CONTROL,ROOT,read,write,sha


def main():
    env=read(CONTROL/'runtime/ENV_READY.json');assert env['status']=='PACKED_AND_VERIFIED'
    assert read(CONTROL/'CPU_TESTS.json')['status']=='PASSED'
    configs=read(CONTROL/'PREPARED_BASE.json');bootstrap=(ROOT/'jobio/bootstrap.py').read_text()
    for kind,config in configs.items():
        run=Path(config['shared_root']);config.update(env_archive=env['path'],env_sha256=env['sha256'],env_bytes=env['bytes'])
        write(run/'IO_BOOTSTRAP.json',config)
        for mode in (['train','export','score','report'] if kind=='a2wide' else ['smoke','train','export','score','disabled_export','disabled_score','report']):
            gpu=config['world_size'] if mode in ['smoke','train'] else 4 if mode.endswith('export') else 1 if mode.endswith('score') else 0
            header=f'''#!/bin/bash
#SBATCH --job-name={"A2wide_IO" if kind=="a2wide" else "RCGG_IO"}_{mode}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition={"a6000" if kind=="a2wide" else "3090,4090,a6000"}
#SBATCH --cpus-per-task={32 if gpu==8 else 16 if gpu==4 else 8}
#SBATCH --mem={240 if gpu==8 else 192 if gpu==4 else 64}G
#SBATCH --time={96 if mode=="train" else 4 if mode=="smoke" else 24 if gpu else 2}:00:00
#SBATCH --no-requeue
#SBATCH --output={run}/reports/LOGS/{mode}-%j.out
#SBATCH --error={run}/reports/LOGS/{mode}-%j.err
'''
            if kind=='a2wide':header+='#SBATCH --nodelist=3dimage-15\n'
            if gpu:header+=f'#SBATCH --gres=gpu:{gpu}\n'
            encoded=base64.b64encode(json.dumps(config).encode()).decode()
            code=bootstrap+f"\nmain(json.loads(base64.b64decode('{encoded}')),{mode!r})\n"
            ast.parse(code)
            path=run/(mode+'.sbatch');path.write_text(header+"set -euo pipefail\nexport PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1\n/usr/bin/python3 - <<'JOBIO_BOOTSTRAP'\n"+code+'\nJOBIO_BOOTSTRAP\n')
            subprocess.run(['bash','-n',str(path)],check=True)
    # Every data/config/source/script file is pinned; execution validates the
    # authenticated payload plus exact asset hashes before Torch workers start.
    for kind in configs:
        run=CONTROL/kind
        paths=sorted([*run.glob('*.sbatch'),run/'IO_BOOTSTRAP.json',run/'SOURCE_SHA256SUMS'])
        (run/'LAUNCH_SHA256SUMS').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in paths))
    write(CONTROL/'READY.json',dict(status='PASSED',tensorboard=False,env_sha256=env['sha256'],a2wide_resume_step=2250,remaining_updates=1922,rcgg='fresh4 after original smoke/pilot gates',GPU_validation='PENDING',persistent_root=str(CONTROL),source_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    print(CONTROL)
if __name__=='__main__':main()
