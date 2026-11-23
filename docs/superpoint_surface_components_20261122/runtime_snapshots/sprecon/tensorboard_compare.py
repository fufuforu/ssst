"""Read-only baseline history + live B1/B2 curves + separate epoch4 held-out metrics."""
from pathlib import Path
import argparse,hashlib,json,math,time

ARMS=('B0','B1','B2')
ALIASES=dict(B0='SPToken_B0_baseline_epoch4',B1='SPToken_B1_superpoint_init',B2='SPToken_B2_local_support')
FIELDS=('psnr','ssim','lpips','depth_mae_m','depth_rmse_m')


def write(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temporary.replace(path)


def summarize(rows,arm,expected_windows=1860):
    assert rows and all(r['arm']==arm for r in rows),'Wrong evaluation arm'
    identities=[(r['window'],r['split'],r['frame']) for r in rows]
    assert len(identities)==len(set(identities)),'Duplicate metric views'
    windows={r['window'] for r in rows};assert len(windows)==expected_windows,'Incomplete window set'
    for window in windows:
        subset=[r for r in rows if r['window']==window]
        assert sum(r['split']=='context' for r in subset)==2
        assert sum(r['split']=='novel' for r in subset)==4
    result={}
    for split in ('novel','context'):
        group=[r for r in rows if r['split']==split]
        for field in FIELDS:
            values=[float(r[field]) for r in group if r[field] is not None]
            assert values and all(math.isfinite(v) for v in values)
            result[f'eval_epoch4/{split}_{field}']=sum(values)/len(values)
    return result


def prepare(run,baseline):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    base=run/'tensorboard_comparison';base.mkdir(exist_ok=True)
    copied=base/'B0_baseline_epoch4';copied.mkdir(exist_ok=True)
    files=sorted(baseline.glob('events.out.tfevents.*'));assert files,'No historical baseline events'
    for file in files:
        link=copied/file.name
        if link.is_symlink():assert link.resolve()==file.resolve()
        else:assert not link.exists();link.symlink_to(file.resolve())
    paths=dict(B0=str(copied),B1=str(run/'B1/tensorboard'),B2=str(run/'B2/tensorboard'))
    accumulator=EventAccumulator(str(baseline),size_guidance={'scalars':0});accumulator.Reload()
    evidence={}
    for tag in ('train/loss_recon','train/psnr_context','train/psnr_novel','lr/native'):
        values=accumulator.Scalars(tag);assert values and values[-1].step==4172,(tag,values[-1].step)
        evidence[tag]=dict(points=len(values),last_step=values[-1].step,last_value=values[-1].value)
    config=dict(run=str(run),aliases={ALIASES[arm]:paths[arm] for arm in ARMS},paths=paths,
        baseline_history=str(baseline),baseline_events=[str(f) for f in files],baseline_scalar_evidence=evidence,
        optimizer_updates_per_epoch=1043,epoch4_step=4172,
        training_tags=['train/loss_recon','train/psnr_context','train/psnr_novel','lr/native'],
        training_novel_is_training_target_views=True,
        evaluation_tags='eval_epoch4/novel_* and eval_epoch4/context_*; written only after successful full held-out evaluation',
        no_baseline_weights_or_logs_modified=True)
    write(base/'CONFIGURATION.json',config)
    return config


def export(run,arm):
    from torch.utils.tensorboard import SummaryWriter
    config=json.loads((run/'tensorboard_comparison/CONFIGURATION.json').read_text())
    folder=run/arm/'evaluation';receipt=json.loads((folder/'COMPLETE.json').read_text())
    assert receipt['status']=='PASSED' and receipt['windows']==1860 and receipt['parameter_updates']==0
    files=sorted(folder.glob('metrics_rank*.json'));assert len(files)==(4 if arm=='B0' else 8)
    rows=[];digest=hashlib.sha256()
    for file in files:
        data=file.read_bytes();digest.update(file.name.encode());digest.update(data);rows+=json.loads(data)
    metrics=summarize(rows,arm)
    output=run/'tensorboard_comparison'/f'EXPORT_{arm}.json'
    if output.exists():
        old=json.loads(output.read_text());assert old['metrics_sha256']==digest.hexdigest(),'Existing export uses different results'
        return old
    with SummaryWriter(config['paths'][arm]) as writer:
        for tag,value in metrics.items():writer.add_scalar(tag,value,4172)
        writer.add_text('protocol/evaluation','Epoch4 only: 1860 held-out windows, Context2+Novel4. FP32 RGB evaluation, raw metric depth; no GT-depth alignment.',4172)
        writer.flush()
    result=dict(status='EXPORTED',arm=arm,step=4172,windows=1860,metrics_sha256=digest.hexdigest(),metrics=metrics,logdir=config['paths'][arm])
    write(output,result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);p.add_argument('--arm',choices=ARMS);p.add_argument('--baseline-history',type=Path)
    args=p.parse_args();run=args.run.resolve()
    result=export(run,args.arm) if args.arm else prepare(run,args.baseline_history.resolve())
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
