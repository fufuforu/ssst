"""Prepare only the two explicitly authorized recoveries under /space/mawb."""
import ast,hashlib,json,os,shutil,subprocess,tarfile
from pathlib import Path
from jobio.transform import no_tensorboard,wide_resume,protocol
ROOT=Path(__file__).resolve().parents[1]
CONTROL=Path('/space/mawb/experiment_runs/rcgg_a2wide_io_recovery_20261124_v1')
BASE=ROOT/'experiments/stage_a_20261123_v1/A2/model_code'
OLD_WIDE=ROOT/'experiments/stage_a2_anchor1024_a6000_node15_20261124_v2'
OLD_RCGG=ROOT/'experiments/RCGG_4096x16_KNN8_T025_4ep_v2'
REFERENCE=ROOT/'experiments/qpanchor1_instok_numericfix_20261102_v4/reference_manifest.json'
MODES=['smoke','train','export','score','disabled_export','disabled_score','report']

def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def prepare(kind,old):
    run=CONTROL/kind;assert not run.exists(),'Never overwrite an attempt';run.mkdir();(run/'reports/LOGS').mkdir(parents=True)
    shutil.copytree(old/'source',run/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(ROOT/'jobio',run/'source/jobio',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(BASE,run/'model_code',ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git'))
    shutil.copytree(old/'siu3r_protocol',run/'siu3r_protocol',ignore=shutil.ignore_patterns('__pycache__'))
    (run/'B1').mkdir();(run/'B1/train').mkdir();(run/'B1/smoke').mkdir();(run/'B1/pilot/smoke').mkdir(parents=True)
    cfg=read(old/'B1/configuration.json')
    for key in ['run_root','training_root','evaluation_checkpoint','report_directory','artifact_root']:
        cfg[key]=cfg[key].replace(str(old),str(run))
    cfg.update(tensorboard_enabled=False,io_original_run=str(old),io_reference_manifest=str(REFERENCE),io_baseline_diagnostics=str(ROOT/'experiments/stage_a_repairs_20261124_v1/gain/gpu/A2_GEOMETRY_AND_UTILIZATION.csv'),io_policy='Verified node-local Python/code/asset/runtime outputs; periodic verified checkpoint publication; TensorBoard disabled',source_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    trainer=run/'source/sprecon/train.py'
    if kind=='a2wide':
        audit=read(CONTROL/'CHECKPOINT_AUDIT.json');assert audit['status']=='PASSED'
        cfg.update(resume_step=2250,resume_checkpoint=str((ROOT/audit['source']).resolve()),resume_checkpoint_sha256=audit['sha256'])
        trainer.write_text(wide_resume(trainer.read_text()))
        shutil.copytree(old/'B1/smoke',run/'B1/smoke',dirs_exist_ok=True)
        shutil.copy2(old/'B1/PILOT_GATE.json',run/'B1/PILOT_GATE.json')
        for rank in range(4):
            lines=(old/f'B1/train/updates_rank{rank:02d}.jsonl').read_text().splitlines()[:2250]
            assert len(lines)==2250 and all(json.loads(line)['update']==i+1 for i,line in enumerate(lines))
            (run/f'B1/train/updates_rank{rank:02d}.jsonl').write_text('\n'.join(lines)+'\n')
        # Retain original objective isolation and initialization provenance.
        for p in (old/'B1/train').glob('*.json'):
            if p.name.startswith(('ISOLATION_','GT_CAMERA_CONTRACT_','UNDERSTANDING_CONTRACT_')):shutil.copy2(p,run/'B1/train'/p.name)
        shutil.copy2(old/'B1/train/INITIALIZATION_IDENTITY.json',run/'reports/ORIGINAL_INITIALIZATION_IDENTITY.json')
        # Already-fixed report parser; mathematical model and scoring unchanged.
        shutil.copy2(ROOT/'stagea_next/report.py',run/'source/stagea_next/report.py')
        report=run/'source/stagea_next/report.py';report.write_text(report.read_text().replace('新增训练','本实验总训练（含恢复前更新）'))
    else:
        trainer.write_text(no_tensorboard(trainer.read_text()))
        (run/'B1_disabled').mkdir();(run/'B1_disabled/train').symlink_to('../B1/train',target_is_directory=True)
        write(run/'B1_disabled/configuration.json',dict(cfg,run_root=str(run/'B1_disabled'),rcgg_residual_disabled=True))
        # The report's old parent-relative reference is explicit after relocation.
        report=run/'source/rcgg/report.py';text=report.read_text();text=text.replace("olddiag=run.parent/'stage_a_repairs_20261124_v1/gain/gpu/A2_GEOMETRY_AND_UTILIZATION.csv'","olddiag=Path(read(run/'B1/configuration.json')['io_baseline_diagnostics'])");report.write_text(text)
        shutil.copy2(old/'reports/B0_RESULTS.json',run/'reports/B0_RESULTS.json')
        shutil.copy2(old/'reports/CPU_PREFLIGHT.json',run/'reports/ORIGINAL_CPU_PREFLIGHT.json')
    write(run/'B1/configuration.json',cfg)
    path=run/'siu3r_protocol/siu3r_protocol.py';path.write_text(protocol(path.read_text()))
    (run/'tensorboard_comparison').mkdir();write(run/'tensorboard_comparison/CONFIGURATION.json',dict(paths={'B1':str(run/'B1/tensorboard'),'B1_disabled':str(run/'B1/tensorboard_disabled')}))
    files=sorted([*(run/'source').rglob('*.py'),*(run/'model_code').rglob('*.py'),*(run/'siu3r_protocol').glob('*.py'),run/'B1/configuration.json'])
    for p in files:
        if p.suffix=='.py':ast.parse(p.read_text())
    (run/'SOURCE_SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(run))+'\n' for p in files))
    payload=CONTROL/'runtime'/(kind+'_payload.tar')
    with tarfile.open(payload,'w',format=tarfile.PAX_FORMAT) as tar:
        for name in ['source','model_code','siu3r_protocol','B1','B1_disabled','reports','tensorboard_comparison','SOURCE_SHA256SUMS']:
            p=run/name
            if p.exists():tar.add(p,arcname=name,recursive=True)
    gpu_modes=['smoke','train','export','disabled_export'];all_modes=MODES
    assets={}
    def asset(source,digest=None,modes=gpu_modes,packs_root=None):
        source=str(source);digest=digest or sha(source)
        if source in assets:
            assert assets[source]['sha256']==digest;assets[source]['modes']=sorted(set(assets[source]['modes'])|set(modes));return
        assets[source]=dict(source=source,sha256=digest,modes=list(modes))
        if packs_root:assets[source]['packs_root']=str(packs_root)
    for record in cfg['pinned_files']:
        modes=gpu_modes+['score','disabled_score'] if Path(record['path']).name=='vgg16-397923af.pth' else gpu_modes
        asset(record['path'],record['sha256'],modes)
    asset(cfg['source_checkpoint'],cfg['source_sha256'],['smoke','train'])
    asset(cfg['manifest'],cfg['manifest_sha256']);asset('/space/mawb/ssst/group_plus/vggt_understanding_bottleneck_v1/representative128_cohort_20261014.json',cfg['heldout_sha256'])
    asset(cfg['cohort'],cfg['cohort_sha256']);asset(cfg['sam_cache_manifest'],cfg['sam_cache_manifest_sha256'])
    asset(cfg['dataset_snapshot_manifest'],cfg['dataset_snapshot_sha256'],packs_root=Path(cfg['dataset_snapshot_manifest']).parent/'packs')
    asset(REFERENCE,modes=all_modes)
    if kind=='a2wide':asset(cfg['resume_checkpoint'],cfg['resume_checkpoint_sha256'],['train'])
    result=dict(name=kind,kind=kind,shared_root=str(run),control_root=str(CONTROL),base_code=str(BASE),world_size=4 if kind=='a2wide' else 8,payload=str(payload),payload_sha256=sha(payload),assets=list(assets.values()))
    write(run/'IO_BOOTSTRAP_BASE.json',result);print(kind,'payload sealed',flush=True)
    return result

def main():
    assert read(CONTROL/'CHECKPOINT_AUDIT.json')['status']=='PASSED'
    results={kind:prepare(kind,old) for kind,old in [('a2wide',OLD_WIDE),('rcgg',OLD_RCGG)]}
    write(CONTROL/'PREPARED_BASE.json',results)

if __name__=='__main__':main()
