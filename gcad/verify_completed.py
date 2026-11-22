"""Independent post-run verification. Never trains or modifies sealed source."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
import torch
from skimage.metrics import structural_similarity
from gcad.data import read_supervision

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def readcsv(p):return list(csv.DictReader(open(p)))
def main():
    root=Path(__file__).resolve().parents[1];run=root/'experiments/gcad_fresh4_frozen_20261121_v1';doc=root/'docs/gaussian_conditioned_appearance_20261121'
    cfg=json.loads((run/'configuration.json').read_text());complete=json.loads((run/'COMPLETE.json').read_text());assert complete['status']=='PASSED'
    for rel,h in json.loads((run/'SOURCE_MANIFEST.json').read_text()).items():assert sha(run/rel)==h,rel
    for rel,h in complete['files'].items():assert sha(run/rel)==h and sha(doc/rel)==h,rel
    curves=readcsv(run/'TRAINING_CURVES.csv');views=readcsv(run/'PER_VIEW_RESULTS.csv');rooms=readcsv(run/'PER_ROOM_RESULTS.csv');eff=readcsv(run/'EFFICIENCY_COMPARISON.csv');validation=json.loads((run/'VALIDATION.json').read_text())
    assert len(curves)==600 and len(views)==576 and len({(r['arm'],r['window'],r['view']) for r in views})==576
    expected=[cfg['train'][idx]['name'] for idx in cfg['order']];summaries={}
    fresh=torch.load(cfg['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    shared_key='core.reconstruction.post_rgb_delta_head.weight';initial=fresh['model'][shared_key]
    adapter_initial=None
    for arm in ('B0','B1','B2'):
        log=[json.loads(s) for s in (run/'LOGS'/f'{arm}.jsonl').read_text().splitlines()]
        cc=[r for r in curves if r['arm']==arm]
        assert len(log)==len(cc)==200 and [r['step'] for r in log]==list(range(1,201))
        assert [r['window'] for r in log]==expected
        e=next(r for r in eff if r['arm']==arm);checkpoint=run/'CHECKPOINTS'/f'{arm}.pt';assert sha(checkpoint)==e['checkpoint_sha256']
        ck=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False);assert ck['steps']==200
        assert all(int(state['step'])==200 for state in ck['optimizer']['state'].values())
        assert not torch.equal(initial,ck['appearance']['post_rgb_delta_head.weight'])
        v=validation[arm];assert v['geometry_preserved_every_update'] and v['frozen_parameter_hashes_equal'] and v['initialization_exact'] and v['projection']['max_pixel_error']<.002
        if arm!='B0':
            assert ck['appearance']['adapter.out.weight'].abs().max()>0
            for g in v['gradient_checks'][1:]:assert g['norms']['adapter.reduce.weight']>0 and g['norms']['adapter.out.weight']>0
        summaries[arm]=dict(updates=200,ordered_training_windows_match=True,optimizer_steps_all_200=True,head_changed=True,checkpoint_sha256=e['checkpoint_sha256'])
        del ck
    del fresh,initial
    trainrooms={r['scene'].split('_')[0] for r in cfg['train']};legacy={r['scene'].split('_')[0] for r in cfg['evaluation'] if r['cohort']=='legacy8'};new={r['scene'].split('_')[0] for r in cfg['evaluation'] if r['cohort']=='independent8'}
    assert len(new)==len(legacy)==8 and not new&legacy and not trainrooms&(new|legacy)
    maxima=dict(psnr=0.,l1=0.,ssim=0.,depth_mae_m=0.)
    for rec in cfg['evaluation']:
        gt=read_supervision(cfg['data_root'],rec,True);rgb=gt['rgb'][0].numpy();depthgt=gt['depth_m'][0,:,0].numpy()
        for arm in ('B0','B1','B2'):
            data=np.load(run/'predictions'/arm/f'{rec["name"]}.npz');np.testing.assert_array_equal(data['gt'],rgb)
            assert data['rgb'].shape==(6,3,256,256) and np.isfinite(data['rgb']).all()
            for vi in range(6):
                row=next(r for r in views if r['arm']==arm and r['window']==rec['name'] and int(r['view'])==vi)
                image=data['rgb'][vi];delta=image-rgb[vi];dep=data['depth_m'][vi];mask=(depthgt[vi]>0)&np.isfinite(depthgt[vi])&np.isfinite(dep)
                recomputed=dict(psnr=float(-10*np.log10(max(float(np.mean(delta**2)),1e-12))),l1=float(np.abs(delta).mean()),
                    ssim=float(structural_similarity(image.transpose(1,2,0),rgb[vi].transpose(1,2,0),data_range=1.,channel_axis=2)),
                    depth_mae_m=float(np.abs(dep-depthgt[vi])[mask].mean()))
                assert int(row['depth_valid_pixels'])==int(mask.sum())
                for k,value in recomputed.items():
                    error=abs(float(row[k])-value);maxima[k]=max(maxima[k],error);assert error < (1e-4 if k=='psnr' else 1e-6),(arm,rec['name'],vi,k,error)
        print('verified',rec['name'],flush=True)
    # Recompute room macro statistics from view rows, independent of production summary.
    pair={}
    for control in ('B0','B1'):
        diffs=[]
        for rm in sorted(new):
            def avg(arm):
                window_values=[]
                for window in sorted({r['window'] for r in views if r['room']==rm and r['cohort']=='independent8'}):
                    selected=[r for r in views if r['arm']==arm and r['window']==window and r['split']=='novel'];window_values.append(np.mean([float(r['psnr']) for r in selected]))
                return float(np.mean(window_values))
            diffs.append(avg('B2')-avg(control))
        a=np.array(diffs);rng=np.random.default_rng(cfg['seed']);bootstrap=a[rng.integers(0,8,(2000,8))].mean(1)
        pair[control]=dict(delta_psnr=float(a.mean()),CI95=np.quantile(bootstrap,[.025,.975]).tolist(),improved_rooms=int((a>0).sum()),room_deltas=dict(zip(sorted(new),map(float,a))))
        saved=json.loads((run/'DECISION.json').read_text())['paired'][control];np.testing.assert_allclose(a.mean(),saved['delta_psnr'],atol=1e-12);np.testing.assert_allclose(pair[control]['CI95'],saved['room_CI95'],atol=1e-12)
    output=dict(status='PASSED',source_seal_and_result_csv_SHA=True,arms=summaries,view_rows=576,windows_each_arm=32,novel_views_each_arm=128,
        independent_physical_rooms=8,train_eval_physical_rooms_disjoint=True,metrics_recomputed_from_saved_predictions_and_original_GT=maxima,
        LPIPS='stored values checked for finite completeness; VGG inference not independently rerun',
        frozen_geometry='runtime assertions and frozen-parameter SHA checks verified in sealed executed source and receipts; no redundant GPU rerun',paired=pair)
    for r in views:assert all(np.isfinite(float(r[k])) for k in ('psnr','ssim','lpips','l1','depth_mae_m'))
    (doc/'VERIFIED.json').write_text(json.dumps(output,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(output,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
