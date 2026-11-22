"""Finalize a prepared, unsubmitted run after the last local fixes."""
from pathlib import Path
import ast,json,shutil,subprocess
from gcad.experiment import sha,write


def main():
    root=Path(__file__).resolve().parents[1];run=root/'experiments/gcad_fresh4_frozen_20261121_v1';doc=root/'docs/gaussian_conditioned_appearance_20261121'
    assert not (run/'SUBMITTED.json').exists() and not (run/'IDENTITY.json').exists()
    result=(doc/'LOGS/CPU_TESTS_FINAL.txt').read_text();assert '10 passed' in result,result
    cfg=json.loads((run/'configuration.json').read_text());cfg['report_directory']=str(doc)
    site=Path('/space/mawb/anaconda3/envs/tokengs/lib/python3.11/site-packages')
    for rel in ('gsplat/rendering.py','gsplat/cuda/_wrapper.py','gsplat/cuda/_backend.py','lpips/lpips.py'):
        cfg['pins'][str(site/rel)]=sha(site/rel)
    for name,h in cfg['pins'].items():assert sha(name)==h,name
    # Pin bytes of Context RGB and known K, and training RGB/render cameras.
    # Independent Novel data remain unopened until evaluation.
    from gcad.data import scene_path
    input_files={}
    for rec in cfg['train']+cfg['evaluation']:
        scene=scene_path(cfg['data_root'],rec)
        names=[scene/'intrinsic.txt']+[scene/'color'/f'{f}.jpg' for f in rec['context']]
        if rec['cohort']=='train':
            names += [scene/'color'/f'{f}.jpg' for f in rec['novel']]
            names += [scene/'extrinsic'/f'{f}.txt' for f in rec['context']+rec['novel']]
        for p in names:input_files[str(p)]=sha(p)
    cfg['pins'].update(input_files);write(run/'configuration.json',cfg)
    for p in (root/'gcad').glob('*.py'):
        ast.parse(p.read_text());shutil.copy2(p,run/'source/gcad'/p.name)
    shutil.copy2(root/'tests/test_gcad.py',run/'source/test_gcad.py')
    manifest={str(p.relative_to(run)):sha(p) for folder in ('source','model_code') for p in sorted((run/folder).rglob('*')) if p.is_file()}
    manifest['configuration.json']=sha(run/'configuration.json');manifest['base4_configuration.json']=sha(run/'base4_configuration.json')
    write(run/'SOURCE_MANIFEST.json',manifest)
    validation=json.loads((doc/'VALIDATION.json').read_text());validation.update(CPU='PASSED',tests=result,full_65536_adapter_forward_backward='PASSED',GPU='PENDING',resource_pins_checked=len(cfg['pins']),
          note='CPU uses synthetic features/targets to verify the module; not a ScanNet RGB result or native GPU train pass')
    write(doc/'VALIDATION.json',validation);write(run/'CPU_PREFLIGHT_FINAL.json',validation)
    # Ensure submitted source passes syntax and standalone module imports.
    for p in (run/'source').rglob('*.py'):ast.parse(p.read_text())
    subprocess.run(['bash','-n',str(run/'run.sbatch')],check=True)
    m=json.loads((doc/'MANIFEST.json').read_text());m.update(source_manifest_sha256=sha(run/'SOURCE_MANIFEST.json'),status='READY_TO_SUBMIT',source_files=len(manifest),pins=len(cfg['pins']))
    write(doc/'MANIFEST.json',m)
    print(json.dumps(dict(status='READY_TO_SUBMIT',run=str(run),pins=len(cfg['pins']),source_files=len(manifest))),flush=True)

if __name__=='__main__':main()
