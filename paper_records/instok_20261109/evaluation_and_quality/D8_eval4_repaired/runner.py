"""Frozen D4/D8 inference with the SIU3R custom4view input and target frames."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from support import BASE, read, write, sha, verify_run, validate_records, validate_window, align_gt


def setup(arm):
    root = BASE/arm
    os.environ['INSTOK_EVAL_ARM_ROOT'] = str(root)
    from support import resolve_eval_config
    return root, resolve_eval_config(root)


def export(arm, smoke):
    root, cfg = setup(arm)
    verify_run(root)
    if not smoke:
        assert read(root/'SMOKE_PASSED.json')['status'] == 'PASSED'
    sys.path.insert(0,str(root/'code'))
    from scripts.runtime_bootstrap import prepare_runtime
    prepare_runtime(root/'code')
    import torch
    from tokengs.models.instok_D import InstTokD
    from tokengs.models.unified_superpoints import UnifiedQueryConfig
    from tokengs.options import config_defaults
    from native_scannet.core import options as native_options
    from scripts.native_joint4_support import task_state
    from scripts.instok_D_data import build_batch
    from scripts.resilient_esam_cache import install_caches
    from scripts.eval_object_locus_frozen_vggt_posefree_v1 import _official_export_view
    from scripts.evaluate_ssst_validation import save_rgb, save_depth
    from scripts.scannet_data_snapshot import verify_job_snapshot
    from scripts.unposed_gt_protocol import camera_audit
    from write_context4 import write_official_pair
    torch.set_num_threads(4); torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    training = read(root/'training_configuration.json')
    verify_job_snapshot(training)
    saved = torch.load(cfg['checkpoint'],map_location='cpu',mmap=True,weights_only=False)
    assert saved['progress'] == dict(epoch=4,update_in_epoch=0,full_updates=4172)
    assert saved['meta']['code_sha'] == training['code_sha']
    assert saved['meta']['token_count'] == 4096 and saved['meta']['context_views'] == 4
    assert saved['meta']['config'] == training['config']
    assert saved['meta']['cumulative_epochs']==8 and saved['meta']['cumulative_updates']==8344
    opt = config_defaults['train_siu3r_unified_query_v1'].evolve(num_input_views=4,num_views=8)
    from model_eval4 import build_model
    model = build_model(arm,opt,training,UnifiedQueryConfig(**saved['meta']['config'])).cuda()
    assert saved['meta']['omega_identity']==model.frozen_omega.source_identity
    assert saved['meta']['sam_identity']==model.sam_proposals.source_identity
    target = task_state(model)
    assert set(target) == set(saved['model'])
    with torch.no_grad():
        for name,tensor in target.items():
            assert tensor.shape == saved['model'][name].shape
            tensor.copy_(saved['model'][name])
    del saved
    model.requires_grad_(False).eval(); model._anchor_smoke=False
    install_caches(model,training['readonly_frozen_cache'])
    versions = {name:p._version for name,p in model.named_parameters()}
    pairs = read(BASE/'val_pair_4views.json')
    windows = read(root/'cohort.json')['records']
    reference = read(cfg['siu4_export_receipt'])
    assert reference['status']=='PASSED' and reference['windows']==1860 and reference['scenes']==312
    assert reference['protocol_sha256']==sha(BASE/'val_pair_4views.json')
    refrecords = {r['index']:r for r in reference['records']}
    shard = None if smoke else int(os.environ['SLURM_ARRAY_TASK_ID'])
    assert smoke or shard in range(4)
    indices = cfg['smoke_indices'] if smoke else list(range(shard,1860,4))
    scope = 'smoke' if smoke else 'shard_%02d'%shard
    output = Path(cfg['artifact_root'])/scope/'target8'
    output.mkdir(parents=True,exist_ok=False)
    records = []
    with torch.no_grad():
        for index in indices:
            start = time.monotonic(); pair = pairs[index]; w = windows[index]
            assert w['scene'] == pair['scan'] and w['context'] == pair['context_ids'][:2]
            assert w['novel'] == [v for v in pair['target_ids'] if v not in pair['context_ids']]
            batch = build_batch(opt,w,'cuda',supervise_contexts=True)
            frames = batch['frame_ids'][0].cpu().tolist()
            assert frames[:4] == pair['context_ids'] and sorted(frames) == pair['target_ids']
            assert batch['images_input'].shape == (1,4,3,256,256)
            input_sha = hashlib.sha256(batch['images_input'].float().cpu().contiguous().numpy().tobytes()).hexdigest()
            assert input_sha == refrecords[index]['generation_rgb_sha256']
            pred = model.generate_unposed(batch['images_input'],batch['generation_intrinsics'])
            assert model.core.reconstruction.vggt_encoder.last_context_views == 4
            rendered = model.render_generated_gt(pred,batch)
            assert torch.isfinite(rendered['images_pred']).all() and torch.isfinite(rendered['depths_pred']).all()
            fullw = dict(w,context=pair['context_ids'])
            name = pair['scan']+'_context'+'_'.join(map(str,pair['context_ids']))
            write_official_pair(_official_export_view(rendered),batch,fullw,output,target_frames='all')
            folder = output/name
            for sub in ['rgb','rgb_gt','depth','depth_gt']:
                (folder/sub).mkdir(exist_ok=True)
            for v,frame in enumerate(frames):
                fn = pair['scan']+'_'+str(frame)+'.png'
                save_rgb(folder/'rgb'/fn,rendered['images_pred'][0,v])
                save_rgb(folder/'rgb_gt'/fn,batch['images_all'][0,v])
                save_depth(folder/'depth'/fn,rendered['depths_pred'][0,v]/.15)
                save_depth(folder/'depth_gt'/fn,batch['depth_gt_m_all'][0,v])
            validate_window(folder,pair)
            gt_audit=align_gt(folder,Path(reference['output'])/name,pair)
            assert all(not p.requires_grad and p.grad is None and p._version==versions[n]
                       for n,p in model.named_parameters())
            record=dict(index=index,name=name,context_ids=pair['context_ids'],target_ids=pair['target_ids'],
                novel_ids=w['novel'],generation_rgb_sha256=input_sha,
                seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                camera=camera_audit(batch,pred['scene_scale'],False),gt_matches_siu4=True,gt_audit=gt_audit)
            records.append(record)
            with (root/(scope+'_progress.jsonl')).open('a') as stream:
                import json
                stream.write(json.dumps(record)+'\n'); stream.flush()
            print(record,flush=True)
            del pred,rendered,batch
    validate_records(records,indices,pairs)
    receipt=dict(status='PASSED',windows=len(records),scenes=len({pairs[i]['scan'] for i in indices}),
        checkpoint_sha256=cfg['checkpoint_sha256'],protocol_sha256=sha(BASE/'val_pair_4views.json'),
        strict_task_state_keys=len(target),parameter_updates=0,parameter_versions_unchanged=True,
        optimizer_created=False,context_views=4,novel_views=4,target_views=8,output=str(output),records=records,
        renderer='original InstTok SH1 full pixel K gsplat',shard=shard,gt_matches_siu4=True)
    write(root/('SMOKE_EXPORT_COMPLETE.json' if smoke else 'SHARD_%02d_COMPLETE.json'%shard),receipt)


def merge(arm):
    root,cfg=setup(arm); verify_run(root)
    pairs=read(BASE/'val_pair_4views.json'); records=[]; locations=[]
    for shard in range(4):
        rec=read(root/('SHARD_%02d_COMPLETE.json'%shard))
        assert rec['status']=='PASSED' and rec['shard']==shard
        assert rec['checkpoint_sha256']==cfg['checkpoint_sha256']
        assert rec['protocol_sha256']==sha(BASE/'val_pair_4views.json')
        assert rec['parameter_updates']==0 and rec['parameter_versions_unchanged'] and rec['gt_matches_siu4']
        validate_records(rec['records'],range(shard,1860,4),pairs)
        records.extend(rec['records'])
        expected=Path(cfg['artifact_root'])/('shard_%02d'%shard)/'target8'
        assert Path(rec['output'])==expected
        locations.extend((r,expected/r['name']) for r in rec['records'])
    validate_records(records,range(1860),pairs)
    output=Path(cfg['artifact_root'])/'formal'/'target8'; output.mkdir(parents=True,exist_ok=False)
    def link(item):
        r,source=item; validate_window(source,pairs[r['index']])
        shutil.copytree(source,output/r['name'],copy_function=os.link)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(link,locations))
    records.sort(key=lambda r:r['index']); assert len(list(output.iterdir()))==1860
    write(root/'EXPORT_COMPLETE.json',dict(status='PASSED',windows=1860,scenes=312,
        checkpoint_sha256=cfg['checkpoint_sha256'],protocol_sha256=sha(BASE/'val_pair_4views.json'),
        parameter_updates=0,parameter_versions_unchanged=True,optimizer_created=False,
        context_views=4,novel_views=4,target_views=8,output=str(output),records=records,gt_matches_siu4=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('arm',choices=['fresh4','continue8'])
    parser.add_argument('stage',choices=['smoke','smoke_score','shard','merge','score','summary'])
    args=parser.parse_args(); root,cfg=setup(args.arm)
    tag=args.stage+('_'+os.environ['SLURM_ARRAY_TASK_ID'] if args.stage=='shard' else '')
    try:
        if args.stage in ['smoke','shard']:
            export(args.arm,args.stage=='smoke')
        elif args.stage=='merge': merge(args.arm)
        else:
            import scorer
            if args.stage=='score': scorer.score(False)
            elif args.stage=='smoke_score':
                result=scorer.score(True)
                write(root/'SMOKE_PASSED.json',dict(status='PASSED',windows=3,
                    checkpoint_sha256=cfg['checkpoint_sha256'],official_scoring_passed=True,
                    scorer_contract_tolerance=1e-7,novel4_psnr=result['novel4']['psnr']))
            else: scorer.summary()
    except BaseException:
        write(root/(tag.upper()+'_FAILED.json'),dict(status='FAILED',stage=tag,traceback=traceback.format_exc()))
        raise
