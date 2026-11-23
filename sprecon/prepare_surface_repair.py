"""New B3 attempt: immutable shared SAM cache is canonical; online parity is audited."""
from pathlib import Path
import ast,concurrent.futures,hashlib,json,os,re,shutil,stat,subprocess
ROOT=Path(__file__).resolve().parents[1]


def pin_cache(root):
    root=Path(root);files=[];skipped=[]
    for sub in (root/'esam').iterdir():
        if not re.fullmatch('[0-9a-f]{2}',sub.name) or not sub.is_dir() or sub.is_symlink():continue
        for file in sub.iterdir():
            if not re.fullmatch('[0-9a-f]{64}\\.pt',file.name):continue
            s=file.lstat()
            if stat.S_ISREG(s.st_mode):files.append(file)
            else:skipped.append(str(file))
    def sha(file):
        fd=os.open(file,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        with os.fdopen(fd,'rb') as f:
            before=os.fstat(f.fileno());assert stat.S_ISREG(before.st_mode)
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1024**2),b''):h.update(block)
            after=os.fstat(f.fileno());assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns)
        return file.stem,h.hexdigest()
    entries={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,(key,digest) in enumerate(pool.map(sha,files)):
            entries[key]=digest
            if (i+1)%2000==0:print('Pinned SAM entries '+str(i+1)+'/'+str(len(files)),flush=True)
    assert entries
    return dict(cache_root=str(root),entries=entries,nonregular_entries_excluded=skipped,policy='Exact cache payload SHA256 is authoritative for shared B1/B2/B3 initialization; no mask reordering, replacement, or shared writes.')


def main():
    old=ROOT/'experiments/superpoint_surface_components_20261122_v1';run=ROOT/'experiments/superpoint_surface_components_20261122_v2';doc=ROOT/'docs/superpoint_surface_components_20261122'
    assert not run.exists(),'Never overwrite a prior attempt';run.mkdir()
    shutil.copytree(old/'source',run/'source',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'sprecon/sam_cache_parity.py',run/'source/sprecon/sam_cache_parity.py')
    shutil.copy2(ROOT/'sprecon/prepare_surface_repair.py',run/'source/sprecon/prepare_surface_repair.py')
    trainer=run/'source/sprecon/train.py';text=trainer.read_text();needle='from scripts.resilient_esam_cache import install_caches as install_readonly_caches';assert text.count(needle)==1
    trainer.write_text(text.replace(needle,'from sprecon.sam_cache_parity import install_caches as install_readonly_caches'))
    for folder in ('model_code','tensorboard_comparison'):(run/folder).symlink_to((old/folder).resolve(),target_is_directory=True)
    shutil.copytree(old/'siu3r_protocol',run/'siu3r_protocol',ignore=shutil.ignore_patterns('__pycache__'))

    export=run/'siu3r_protocol/export_original.py';export_text=export.read_text()
    assert 'from scripts.resilient_esam_cache import install_caches' in export_text
    export_text=export_text.replace('from scripts.resilient_esam_cache import install_caches','from sprecon.sam_cache_parity import install_caches')
    assert 'model._anchor_smoke=False;install_caches' in export_text
    export_text=export_text.replace('model._anchor_smoke=False;install_caches','model._anchor_smoke=False;model._anchor_diagnostic_config=cfg;install_caches')
    export.write_text(export_text)

    arm=run/'B3';arm.mkdir();artifacts=Path('/space/blocks/mawb_superpoint_surface_components_20261122_v2');assert not artifacts.exists()
    (artifacts/'B3/train').mkdir(parents=True);(artifacts/'B3/siu3r').mkdir()
    for folder in ('train','siu3r'):(arm/folder).symlink_to(artifacts/'B3'/folder,target_is_directory=True)
    for folder in ('smoke','smoke_tensorboard','LOGS'):(arm/folder).mkdir()
    assert not list((old/'B3/tensorboard').glob('events.out.tfevents.*')),'Do not mix an existing formal run'
    (arm/'tensorboard').symlink_to(old/'B3/tensorboard',target_is_directory=True)
    cfg=json.loads((old/'B3/configuration.json').read_text());pins=pin_cache(cfg['readonly_frozen_cache']);pinfile=run/'SAM_CACHE_SHA256.json';pinfile.write_text(json.dumps(pins,sort_keys=True,indent=2)+'\n')
    cfg.update(run_root=str(arm),training_root=str(arm/'train'),artifact_root=str(artifacts),evaluation_checkpoint=str(arm/'train/checkpoint_final_live.pt'),sam_cache_manifest=str(pinfile),sam_cache_manifest_sha256=hashlib.sha256(pinfile.read_bytes()).hexdigest(),
        runtime_repair='Shared SAM cache pinned by content SHA256; cache/online ordering and hardware boundary differences audited without replacing canonical cached masks; within-device online determinism remains strict',
        runtime_repair_of=str(old),source_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    source=run/'source';cfg['method_package_sha256']=hashlib.sha256(''.join(str(f.relative_to(source))+hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(source.rglob('*.py'))).encode()).hexdigest();(arm/'configuration.json').write_text(json.dumps(cfg,indent=2)+'\n')
    for file in [old/'train.sh',*old.glob('*.sbatch')]:
        text=file.read_text().replace(str(old),str(run)).replace('SP_B3_','SP_B3_fixv2_')
        for stage in ('train','export','score','report'):
            text=text.replace(f'/LOGS/{stage}-%j',f'/LOGS/{stage}-fixv2-%j')
        (run/file.name).write_text(text)
    for file in [*source.rglob('*.py'),*run.joinpath('siu3r_protocol').glob('*.py')]:ast.parse(file.read_text())
    for file in [*run.glob('*.sbatch'),run/'train.sh']:subprocess.run(['bash','-n',str(file)],check=True)
    files=sorted([*source.rglob('*.py'),*run.joinpath('siu3r_protocol').glob('*.py'),*run.glob('*.sbatch'),run/'train.sh',arm/'configuration.json',pinfile])
    (run/'SOURCE_SHA256SUMS').write_text(''.join(hashlib.sha256(file.read_bytes()).hexdigest()+'  '+str(file.relative_to(run))+'\n' for file in files))
    subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=run,stdout=subprocess.DEVNULL,check=True)
    if not (doc/'MANIFEST_failed_86887.json').exists():shutil.copy2(doc/'MANIFEST.json',doc/'MANIFEST_failed_86887.json')
    record=dict(status='PREPARED_NOT_SUBMITTED',run=str(run),failed_run=str(old),failure='rank4 exact cache/online SAM equality during smoke; zero formal updates',formal_updates=4172,epochs=4,sam_pinned_entries=len(pins['entries']),sam_pin_manifest_sha256=cfg['sam_cache_manifest_sha256'],source_sha256=hashlib.sha256((run/'SOURCE_SHA256SUMS').read_bytes()).hexdigest(),source_git_commit=cfg['source_git_commit'],baseline_B1_B2_sources_unchanged=True,same_canonical_SAM_cache_and_order=True,gpu_smoke='PENDING',tensorboard_alias='SPToken_B3_surface_components',tensorboard_logdir=str(old/'B3/tensorboard'))
    (run/'PREPARED.json').write_text(json.dumps(record,indent=2)+'\n');(doc/'B3_CACHE_REPAIR_PREPARED.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))

if __name__=='__main__':main()
