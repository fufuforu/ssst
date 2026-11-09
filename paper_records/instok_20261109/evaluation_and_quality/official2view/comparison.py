import csv,json
from pathlib import Path

def write_comparison(base, result):
    w=base.parent.parent
    official=result['target6']
    native={k:official[k] for k in ['absrel','rmse','psnr','ssim','lpips']}
    for view in ['context','target']:
        for key in ['miou','pq']:native[view+'_'+key]=official[view+'_'+key]*100
        native[view+'_map']=official[view+'_map']['map']*100
    rows=[dict(model='SIU3R_public_epoch100_2view',**native,Novel4_PSNR=result['novel4']['psnr'],Novel4_SSIM=result['novel4']['ssim'],Novel4_LPIPS=result['novel4']['lpips'])]
    sources={'InstTok_1024_fresh4':'qpanchor1_instok_numericfix_20261102_v4/adapted','InstTok_1024to4096_total8':'qpanchor1_instok_tokenonly4096_continue_4gpu_a6000_20261103_v5/continue','InstTok_4096fresh_total8':'qpanchor1_instok_tokenonly4096_fresh4_continue4_20261105_v1/continue'}
    for name,path in sources.items():
        root=w/'experiments'/path
        assert json.loads((root/'FORMAL_COMPLETE.json').read_text())['status']=='PASSED'
        d=json.loads((root/'RESULTS.json').read_text());assert d['windows']==1860 and d['scenes']==312
        rows.append(dict(model=name,**d['native'],Novel4_PSNR=d['novel']['result']['psnr'],Novel4_SSIM=d['novel']['result']['ssim'],Novel4_LPIPS=d['novel']['result']['lpips']))
    with (base/'COMPARISON.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (base/'COMPARISON.json').write_text(json.dumps(dict(status='PASSED',rows=rows,units='segmentation percent; reconstruction native',RGB_scope='Target6; strictNovel4 separately',caveat='Same input windows/GT/scorer; SIU3R official native rendering vs InstTok fixed metric full-K SH1; paper25.96 scope/reproduction not assumed'),indent=2)+'\n')
