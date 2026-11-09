import os,sys,shutil,traceback
from common import BASE,ARTIFACT,read,write,sha,verify
sys.path.insert(0,str(BASE/'official_source'))
def merge():
    verify();records=[]
    for shard in range(4):
        folder=ARTIFACT/('shard_%02d'%shard);receipt=read(folder/'RENDER_COMPLETE.json');assert receipt['status']=='PASSED'
        expected=read(BASE/'SHARD_PLAN.json')['shards'][shard]['indices'];assert [r['index'] for r in receipt['records']]==expected
        for mode in ['fullK','FoV']:
            dest=ARTIFACT/'formal'/mode/'all';dest.mkdir(parents=True,exist_ok=True)
            for r in receipt['records']:
                source=folder/mode/'all'/r['name'];target=dest/r['name']
                for sub,count in [('rgb',6),('depth',6),('rgb_gt',6),('depth_gt',6),('context_seg_pred',2),('context_seg_gt',2),('target_seg_pred',6),('target_seg_gt',6)]:
                    assert len(list((source/sub).glob('*.png')))==count,(source,sub)
                shutil.copytree(source,target,copy_function=os.link)
        records.extend(receipt['records'])
    assert sorted(r['index'] for r in records)==list(range(1860));assert len({r['name'].split('_context')[0] for r in records})==312
    write(BASE/'EXPORT_COMPLETE.json',dict(status='PASSED',records=sorted(records,key=lambda r:r['index']),windows=1860,scenes=312,parameter_updates=0))
def score(smoke=False):
    import torch
    from src.evaluator import Evaluator
    from src.config import EvaluatorCfg
    from src.utils.scannet_constant import PANOPTIC_SEMANTIC2NAME,STUFF_CLASSES,THING_CLASSES
    from metrics import segmentation,reduce_scores
    verify();torch.set_num_threads(4)
    receipt=read(ARTIFACT/'smoke'/'RENDER_COMPLETE.json') if smoke else read(BASE/'EXPORT_COMPLETE.json');assert receipt['status']=='PASSED'
    records=receipt['records'];folder=ARTIFACT/('smoke' if smoke else 'formal')
    cohort=read(BASE/'cohort.json')['records'];pairs=[dict(target_ids=w['frame_ids'],context_ids=w['context']) for w in cohort]
    results={}
    for mode in ['fullK','FoV']:
        root=folder/mode/'all'
        cfg=EvaluatorCfg(dataset_name='scannet',id2label=PANOPTIC_SEMANTIC2NAME,stuffs=STUFF_CLASSES,things=THING_CLASSES,device='cuda',eval_context_miou=False,eval_context_pq=False,eval_context_map=False,eval_target_miou=False,eval_target_pq=False,eval_target_map=False)
        e=Evaluator(cfg);e.setup();target6=e.evaluate(str(root));del e;torch.cuda.empty_cache()
        results[mode]=dict(target6=target6,**reduce_scores(root,records,pairs))
    seg=segmentation(folder/'FoV'/'all',[r['name'] for r in records])
    if smoke:
        native_cfg=EvaluatorCfg(dataset_name='scannet',id2label=PANOPTIC_SEMANTIC2NAME,stuffs=STUFF_CLASSES,things=THING_CLASSES,device='cpu',eval_image_quality=False,eval_depth_quality=False)
        native=Evaluator(native_cfg);native.setup();expected=native.evaluate(str(folder/'FoV'/'all'))
        def check(a,b):
            if isinstance(a,dict):
                assert set(a)==set(b)
                for k in a:check(a[k],b[k])
            elif isinstance(a,list):
                assert len(a)==len(b)
                for x,y in zip(a,b):check(x,y)
            else:assert abs(a-b)<1e-7,(a,b)
        check(seg,expected)
        write(BASE/'SMOKE_SCORER_CONTRACT.json',dict(status='PASSED',tolerance=1e-7,comparison='RLE streaming against native official evaluate'))
    for mode in results:results[mode]['target6'].update(seg)
    paired_delta={scope:{k:results['FoV'][scope][k]-results['fullK'][scope][k] for k in ['psnr','ssim','lpips','absrel','rmse']} for scope in ['target6','novel4','context2']}
    result=dict(status='PASSED',windows=len(records),scenes=len({r['name'].split('_context')[0] for r in records}),paired_delta=paired_delta,**results,checkpoint_sha256=read(BASE/'configuration.json')['source_sha256'],parameter_updates=0,intervention='Same frozen Gaussian payloads and cameras; official FoV RGB/depth SH1; full-K semantic predictions held fixed',unit_conversion='Fixed public->official computational units gain10/.15; geometry and translations scaled together, covariance squared; original .015..15 public camera-z center clipping; returned depth inverse gain')
    write(BASE/('SMOKE_RESULTS.json' if smoke else 'RESULTS.json'),result)
    if not smoke:write(BASE/'FORMAL_COMPLETE.json',dict(status='PASSED',results_sha256=sha(BASE/'RESULTS.json'),windows=1860,scenes=312))
    return result

def summary():
    verify();result=read(BASE/'RESULTS.json');receipt=read(BASE/'FORMAL_COMPLETE.json');assert receipt['status']==result['status']=='PASSED' and sha(BASE/'RESULTS.json')==receipt['results_sha256']
    cfg=read(BASE/'configuration.json');old=read(cfg['baseline_results']);official=read(BASE/'official2view_reference.json')
    rows=['# a组固定SH1权重：官方FoV渲染对照','', '| 口径 | 原a组记录 | 本次配对full-K | 本次官方FoV | FoV - full-K | SIU3R官方2view |','|---|---:|---:|---:|---:|---:|']
    for scope,previous in [('target6',old['native']['psnr']),('novel4',old['novel']['result']['psnr'])]:
        rows.append('| %s PSNR | %.6f | %.6f | %.6f | %+.6f | %.6f |'%(scope,previous,result['fullK'][scope]['psnr'],result['FoV'][scope]['psnr'],result['paired_delta'][scope]['psnr'],official[scope]['psnr']))
    rows+=['','语义预测、相机和SH1系数固定；仅RGB/深度光栅化路径变化。包含官方FoV投影及其光栅化实现差异，不能将变化全部归因于主点处理。','本次为固定权重推理对照，没有重训；另行提交的SH4训练是独立实验。']
    (BASE/'COMPARISON.md').write_text('\n'.join(rows)+'\n')
    write(BASE/'SUMMARY_COMPLETE.json',dict(status='PASSED',results_sha256=sha(BASE/'RESULTS.json'),paired_delta=result['paired_delta'],parameter_updates=0))
if __name__=='__main__':
    stage=sys.argv[1]
    try:
        verify()
        if stage=='smoke_score':
            score(True)
            write(BASE/'SMOKE_PASSED.json',dict(status='PASSED',windows=3,reused_frozen_predictions=True,paired_fullK_scored=True,parameter_updates=0,source_run='/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/instok_a_SH1_officialFoV_eval_20261108_v1'))
        elif stage=='merge':merge()
        elif stage=='score':score()
        elif stage=='summary':summary()
        else:raise ValueError(stage)
    except BaseException:
        write(BASE/(stage.upper()+'_FAILED.json'),dict(status='FAILED',traceback=traceback.format_exc()));raise
