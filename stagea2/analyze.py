"""Read-only Stage A artifact reuse. Refuses to overwrite an A2 output directory."""
import argparse,csv,json,hashlib,sys
from pathlib import Path
import numpy as np
import torch
from stagea2.metrics import cloud_geometry,token_metrics
from stagea2.statistics import ci_rooms,regression,bh,matched,probe

def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(exist_ok=False,parents=True);out=a.out;source=a.source;torch.set_num_threads(1)
    records=json.loads((source/'windows.json').read_text())['records'];raw=readcsv(source/'reports/ALL_RESULTS.csv')
    index={(r['window'],int(r['token_id']),r['protocol'],r['arm']):r for r in raw if r['budget_mode']=='mechanism'}
    gains=readcsv(source/'reports/marginal/GAINS.csv');gains={(r['window'],int(r['token_id'])):r for r in gains if r['protocol']=='P1' and r['budget_mode']=='mechanism'}
    allrows=[];files={};states={};util=[]
    for wi,record in enumerate(records):
        folder=source/'full'/f'window{wi:02d}'
        features=json.loads((folder/'TOKEN_FEATURES.json').read_text())['features'];skip={r['token']:r['reason'] for r in json.loads((folder/'SKIPPED.json').read_text())}
        state=torch.load(folder/'BASELINE_STATE.pt',map_location='cpu',weights_only=False);geometry=cloud_geometry(state['cloud_points'].numpy());states[wi]=state
        for path in [folder/'BASELINE_STATE.pt',folder/'TOKEN_FEATURES.json',folder/'SKIPPED.json',folder/'RESULTS.csv']:
            if path.exists():files[str(path)]=sha(path)
        for f in features:
            if not f['selected_labels']:continue
            t=f['token_id'];key=(record['name'],t);valid=key in gains
            r=dict(id=f'window{wi:02d}/token{t:04d}',room=record['scene'].split('_')[0],window=record['name'],window_index=wi,token_id=t,completed=valid,skip_reason=skip.get(t,''),**token_metrics(state,f,geometry))
            if valid:
                gr=gains[key]
                for k in ['delta_T','delta_G','delta_TG','descriptive_interaction','L0_mse','L1_mse','L2_mse','L3_mse']:r[k]=float(gr[k])
                r['relative_gain']=r['delta_T']-r['delta_G']
                p0=index[key+('P0','L0')];p1=index[key+('P1','L0')]
                r['baseline_rgb_mse']=float(p0['rgb_mse']);r['local_pixels']=sum(json.loads(p0['local_pixels'])[0]);r['log_context_mass']=float(np.log1p(r['context_mass']));r['log_pixels']=float(np.log1p(r['local_pixels']))
                r['copy_advantage']=float(index[key+('P1','L1_copy')]['rgb_mse'])-float(index[key+('P1','L1')]['rgb_mse'])
                r['joint_minus_densify']=r['delta_TG']-r['delta_G'];r['joint_minus_split']=r['delta_TG']-r['delta_T']
                token=folder/f'token{t:04d}'
                for arm in ['L0','L1','L1_copy','L2','L3']:
                    p0=index[key+('P0',arm)];p1=index[key+('P1',arm)]
                    u=dict(id=r['id'],room=r['room'],arm=arm,parameters=int(p1['trainable_parameters']),P0_mse=float(p0['rgb_mse']),P1_mse=float(p1['rgb_mse']),
                           P0_minus_baseline=float(p0['rgb_mse'])-r['baseline_rgb_mse'],adaptation_improvement=float(p0['rgb_mse'])-float(p1['rgb_mse']),
                           seconds=float(p1['elapsed_seconds']),peak_gpu_bytes=int(p1['peak_gpu_bytes']))
                    for protocol in ['P0','P1']:
                        w=np.load(token/f'mechanism_{arm}_{protocol}_CONTRIBUTION.npy');u[protocol+'_ess']=float(w.sum()**2/max((w*w).sum(),1e-12));u[protocol+'_low_fraction']=float((w<=1e-4).mean())
                        if arm=='L2':u[protocol+'_new32_mass_fraction']=float(w[64:].sum()/max(w.sum(),1e-12));u[protocol+'_new32_effective']=int((w[64:]>1e-4).sum())
                    util.append(u)
            allrows.append(r)
        print(folder.name,'complete',sum(r['completed'] for r in allrows),flush=True)
    rows=[r for r in allrows if r['completed']];assert len(rows)==62 and len(allrows)==112
    csvwrite(out/'CANDIDATES_112.csv',allrows);csvwrite(out/'TOKEN_METRICS_AND_GAINS_62.csv',rows);csvwrite(out/'INITIALIZATION_AND_UTILIZATION.csv',util)
    controls=['baseline_rgb_mse','context_texture_gradient','log_context_mass','log_pixels','effective_gs']
    tests=[]
    for feature,target in [('structural_proxy','delta_T'),('structural_proxy','relative_gain'),('coverage_gap_proxy','delta_G'),('coverage_gap_proxy','relative_gain')]:
        other='coverage_gap_proxy' if feature=='structural_proxy' else 'structural_proxy'
        tests.append(regression(rows,feature,target,controls+[other]))
    bh(tests);write(out/'PRIMARY_CONDITIONAL.json',tests)
    sensitivity=[]
    for f in ['normal_diversity','two_plane_improvement','two_plane_angle_deg','plane_residual_fraction','gs_plane_residual_fraction','anchor_plane_residual_fraction','coverage_distance_spacing','contribution_ess','low_contribution_fraction','oracle_gt_depth_edge_fraction']:
        for y in ['delta_T','delta_G','relative_gain']:
            sensitivity.append(regression(rows,f,y,controls,nboot=500))
    bh(sensitivity);write(out/'EXPLORATORY_CONDITIONAL.json',sensitivity)
    matches=[matched(rows,'structural_proxy','relative_gain',controls+['coverage_gap_proxy']),matched(rows,'coverage_gap_proxy','delta_G',controls+['structural_proxy'])];write(out/'MATCHING.json',matches)
    probes=[probe(rows,['context_texture_gradient','log_context_mass','effective_gs']),probe(rows,['context_texture_gradient','log_context_mass','effective_gs','structural_proxy','coverage_gap_proxy','scale_to_cloud_spacing'])];write(out/'LOSO_PROBES.json',probes)
    summary={k:ci_rooms(rows,k) for k in ['delta_T','delta_G','delta_TG','relative_gain','copy_advantage','joint_minus_densify','joint_minus_split','descriptive_interaction']}
    summary['utilization']={arm:{k:ci_rooms([r for r in util if r['arm']==arm],k) for k in ['P0_minus_baseline','adaptation_improvement','P0_ess','P1_ess','P1_low_fraction','seconds','parameters']+(['P0_new32_mass_fraction','P1_new32_mass_fraction','P1_new32_effective'] if arm=='L2' else [])} for arm in ['L0','L1','L1_copy','L2','L3']}
    thresholds={k:float(np.median([r[k] for r in rows])) for k in ['structural_proxy','coverage_gap_proxy']}
    groups=[]
    for r in rows:
        high_s=r['structural_proxy']>thresholds['structural_proxy'];high_p=r['coverage_gap_proxy']>thresholds['coverage_gap_proxy'];r['group']='C3' if high_s and high_p else 'C1' if high_s else 'C2' if high_p else 'C4'
    for group in ['C1','C2','C3','C4']:
        rr=[r for r in rows if r['group']==group]
        if rr:groups.append(dict(group=group,**{k:ci_rooms(rr,k) for k in ['delta_T','delta_G','delta_TG','L0_mse','L1_mse','L2_mse','L3_mse']}))
    summary['groups']=groups;summary['thresholds']=thresholds;summary['feature_correlation']=float(np.corrcoef([r['structural_proxy'] for r in rows],[r['coverage_gap_proxy'] for r in rows])[0,1]);summary['neither_positive']=sum(r['delta_T']<=0 and r['delta_G']<=0 for r in rows)
    summary['selection_bias']={k:{str(valid):ci_rooms([r for r in allrows if r['completed']==valid],k) for valid in [True,False]} for k in ['structural_proxy','coverage_gap_proxy','context_mass','effective_gs','oracle_gt_depth_edge_fraction','gs_cloud_distance_spacing','anchor_contribution_support_jaccard']}
    write(out/'SUMMARY.json',summary)
    plots(out,rows,source,util,groups,thresholds)
    cfg=json.loads((source/'configuration.json').read_text());write(out/'PROVENANCE.json',dict(source=str(source.resolve()),files_sha256=files,checkpoint=cfg['evaluation_checkpoint'],checkpoint_sha256_reference=cfg['checkpoint_sha256'],checkpoint_rehashed=False,seed=20261123,command=sys.argv,torch=torch.__version__,numpy=np.__version__,coordinate_correction='anchors /4; cloud_points and gaussians already public',feature_availability='Hybrid: predicted cloud and GS, weighted support/contribution/texture use GT Context cameras; not strict feed-forward features',completed='CPU artifact reuse only; no new GPU intervention',missing=['dense Context depth/pointmap and predicted camera','GT depth maps and camera reconstruction','strict equal-freedom intervention','GS reallocation','controlled rendered scenes','independent rooms']))
    write(out/'COMPLETE.json',dict(status='CPU_EXPLORATORY_COMPLETE_GPU_CONTROLS_PENDING',candidates=112,completed_tokens=62,rooms=8))

def plots(out,rows,source,util,groups,thresholds):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for num,x,y,title in [(1,'structural_proxy','delta_T','Sparse-cloud structural proxy / Split gain'),(2,'coverage_gap_proxy','delta_G','Coverage candidate / Densify gain')]:
        fig,ax=plt.subplots(figsize=(7,5));sc=ax.scatter([r[x] for r in rows],[r[y] for r in rows],c=[r['baseline_rgb_mse'] for r in rows],cmap='viridis');ax.axhline(0,color='grey');ax.set(xlabel=x,ylabel='Novel local MSE reduction',title=title);fig.colorbar(sc,label='Baseline P0 MSE');fig.tight_layout();fig.savefig(out/f'FIGURE_{num}.png',dpi=160);plt.close(fig)
    colors={'C1':'tab:red','C2':'tab:blue','C3':'tab:purple','C4':'tab:gray'}
    fig,ax=plt.subplots(figsize=(7,5))
    for group in colors:
        rr=[r for r in rows if r['group']==group];ax.scatter([r['delta_T'] for r in rr],[r['delta_G'] for r in rr],c=colors[group],label=group+f' n={len(rr)}')
    ax.axhline(0,color='grey');ax.axvline(0,color='grey');ax.set(xlabel='Split MSE reduction',ylabel='Densify MSE reduction',title='Candidate groups; no verified surface classes');ax.legend();fig.tight_layout();fig.savefig(out/'FIGURE_3.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for j,key in enumerate(['L0_mse','L1_mse','L2_mse','L3_mse']):
        xx=np.arange(len(groups))+(j-1.5)*.18;means=[g[key]['mean'] for g in groups];err=np.array([[m-g[key]['ci95'][0],g[key]['ci95'][1]-m] for m,g in zip(means,groups)]).T
        ax.bar(xx,means,.18,label=key[:2],yerr=err,capsize=2)
    ax.set_xticks(range(len(groups)),[g['group']+f" n={g['L0_mse']['tokens']} / {g['L0_mse']['rooms']} rooms" for g in groups]);ax.set(ylabel='Local RGB MSE; room bootstrap 95% CI',title='Exploratory median groups; unequal parameter budgets');ax.legend();fig.tight_layout();fig.savefig(out/'FIGURE_4.png',dpi=160);plt.close(fig)
    examples=[('low structural proxy',min(rows,key=lambda r:r['structural_proxy'])),('high structural proxy',max(rows,key=lambda r:r['structural_proxy'])),('high coverage-gap proxy',max(rows,key=lambda r:r['coverage_gap_proxy'])),('both nonpositive',min([r for r in rows if r['delta_T']<=0 and r['delta_G']<=0],key=lambda r:r['delta_T']+r['delta_G']))]
    write(out/'EXAMPLES.json',[dict(label=label,id=r['id'],structural_status=r['structural_status']) for label,r in examples])
    for i,(label,r) in enumerate(examples):
        folder=source/'full'/r['id'].split('/')[0];token=source/'full'/r['id'];b=np.load(folder/'BASELINE_IMAGES.npz');mask=torch.load(token/'FIXED_MASK.pt',map_location='cpu',weights_only=False)['mask'][0,2:].numpy();view=int(np.argmax(mask.sum((1,2))))
        fig,axes=plt.subplots(4,5,figsize=(17,12));images=[None]+[np.load(token/f'mechanism_{arm}_P1.npz') for arm in ['L0','L1','L2','L3']]
        for j,d in enumerate(images):
            if d is None:
                axes[0,j].imshow(b['gt'][view].transpose(1,2,0));axes[0,j].set_title('RGB GT');axes[1,j].text(.1,.5,'GT depth: unavailable\nin Stage A saved artifacts');axes[2,j].imshow(mask[view]);axes[2,j].set_title('Frozen target mask');axes[3,j].axis('off')
            else:
                axes[0,j].imshow(d['rgb'][view].transpose(1,2,0));axes[0,j].set_title(['','D0 / L0','D1 / L1','D2 / L2','D3 / L3'][j]);axes[1,j].imshow(d['depth'][view,0],vmin=0,vmax=8,cmap='viridis');axes[2,j].imshow(d['error'][view],vmin=0,vmax=.05,cmap='inferno');g=d['local_gaussians'];w=np.load(token/f'mechanism_{["L0","L1","L2","L3"][j-1]}_P1_CONTRIBUTION.npy');axes[3,j].scatter(g[:,0],g[:,2],c=np.log1p(w),s=8);state=torch.load(folder/'BASELINE_STATE.pt',map_location='cpu',weights_only=False);anchor=state['anchors'][0,r['token_id']].numpy()/4;axes[3,j].scatter(anchor[0],anchor[2],marker='x',c='red');axes[3,j].set_title('GS x/z; Context alpha*T, anchor x')
            for k in range(3):axes[k,j].axis('off')
        fig.suptitle(f"{label}: {r['id']}; sparse proxies do not verify surface truth; heldout view {view}");fig.tight_layout();fig.savefig(out/f'FIGURE_5_{i}.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for arm in ['L0','L1','L1_copy','L2','L3']:
        rr=[r for r in util if r['arm']==arm];axes[0].scatter([r['P0_minus_baseline'] for r in rr],[r['adaptation_improvement'] for r in rr],s=8,label=arm)
    axes[0].set(xlabel='P0 MSE minus native baseline',ylabel='Own P0 to P1 MSE reduction');axes[0].legend()
    rr=[r for r in util if r['arm']=='L2'];axes[1].scatter([r['P0_new32_mass_fraction'] for r in rr],[r['P1_new32_mass_fraction'] for r in rr]);axes[1].set(xlabel='New32 Context mass fraction P0',ylabel='New32 Context mass fraction P1');fig.tight_layout();fig.savefig(out/'INITIALIZATION_UTILIZATION.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
