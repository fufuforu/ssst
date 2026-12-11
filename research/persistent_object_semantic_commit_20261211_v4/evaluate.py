import os,sys,json,time,gc,traceback
import numpy as np
import torch
from common import ROOT,VARIANTS,load,seed,write,sha
from data_adapter import read_sample
import importlib.util
spec=importlib.util.spec_from_file_location('official_evaluation',ROOT/'evaluation/evaluate.py');official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
from selected_metrics import scope_metrics,aggregate
from rgb_metrics import RGBScorer
from ria_diagnostics import compact,annotate,measure
from streamid.losses import frame_loss
from streamid.rendering import context_mask_nms

@torch.no_grad()
def local_metrics(model,frames,semantic,instance):
    out=dict(gt_objects=0,candidate_recalled=0,kept_recalled=0,GT_omitted=0,raw_queries=0,kept_queries=0,reliable_kept=0,
        positive_queries=0,class_correct=0,mask_iou_sum=0.,mask_iou_count=0,GT_best_mask_iou_sum=0.,fragmented_gt=0,predicted_merges=0,generated_queries=0,generated_positive=0,generated_reliable=0,generated_only_recalled_GT=0)
    for t,f in enumerate(frames):
        c=model.c;render=f['local_render'];p=f['class_logits'][0,0].softmax(-1);meta=f['query_support'][0]
        match=frame_loss(f['class_logits'][0,0],render['masks'][0,0],semantic[t],instance[t],c,f['query_valid'][0,0],meta)
        thing=f['query_valid'][0,0].clone();thing[list(meta['stuff_indices'])]=False
        qi,ki=match['positive_queries'],match['positive_gt_columns'];gt=match['gt'];kept=f['local_prediction']['kept']
        out['gt_objects']+=len(gt['ids'])-2;out['raw_queries']+=int(thing.sum());out['kept_queries']+=int(kept.sum());out['positive_queries']+=len(qi)
        masks=(render['masks'][0,0]>=.5)&(render['alpha'][0,0,0]>.05)
        valid=gt['valid'];truth=gt['masks'][2:].bool();qix=thing.nonzero().flatten()
        if len(truth) and len(qix):
            pred=masks[qix];inter=(pred[:,None]&truth[None]&valid).flatten(2).sum(-1).float()
            union=((pred[:,None]|truth[None])&valid).flatten(2).sum(-1).clamp_min(1)
            iou=inter/union;classok=p[qix].argmax(-1)[:,None]==gt['classes'][2:][None]
            good=(iou>=.5)&classok
            recalled=good.any(0);kept_good=good&kept[qix,None]
            out['candidate_recalled']+=int(recalled.sum());out['kept_recalled']+=int(kept_good.any(0).sum());out['GT_omitted']+=int((~kept_good.any(0)).sum())
            out['GT_best_mask_iou_sum']+=float(iou.max(0).values.sum())
            out['fragmented_gt']+=int((kept_good.sum(0)>1).sum())
            # A single predicted mask substantially covering multipleGT objects.
            coverage=inter/truth.flatten(1).sum(-1)[None].clamp_min(1)
            out['predicted_merges']+=int(((coverage>=.5).sum(1)>1)[kept[qix]].sum())
            generated=torch.isin(qix,torch.tensor(meta.get('generated_indices',()),device=qix.device,dtype=torch.long))
            gen_recall=(good&generated[:,None]).any(0);base_recall=(good&(~generated)[:,None]).any(0)
            out['generated_only_recalled_GT']+=int((gen_recall&(~base_recall)).sum())
        generated=set(meta.get('generated_indices',()));out['generated_queries']+=len(generated)
        if len(qi):
            pred=masks[qi];target=gt['masks'][ki].bool();ious=((pred&target)&valid).flatten(1).sum(-1)/((pred|target)&valid).flatten(1).sum(-1).clamp_min(1)
            correct=p[qi].argmax(-1)==match['labels'][qi];reliable=correct&(ious>=.5)&kept[qi]
            out['class_correct']+=int(correct.sum());out['mask_iou_sum']+=float(ious.sum());out['mask_iou_count']+=len(qi);out['reliable_kept']+=int(reliable.sum())
            for j,q in enumerate(qi.tolist()):
                if q in generated:out['generated_positive']+=1;out['generated_reliable']+=int(reliable[j])
    return out

def main():
    variant=sys.argv[1];assert variant in VARIANTS;rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(local);torch.set_num_threads(2);seed();torch.use_deterministic_algorithms(True)
    run=ROOT/'evaluation/run'/variant;run.mkdir(parents=True,exist_ok=True);index=None
    try:
        if (run/f'COMPLETE_rank{rank}.json').exists():return
        model=load(variant,trained=True).eval().requires_grad_(False);scorer=RGBScorer('cuda')
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
        # Each variant lives in a separate process: no inactive-head memory or cross-arm RGB LRU.
        warmup=read_sample(0)
        with torch.no_grad():
            for j in warmup['context_positions']:model.step(warmup['RGB'][j:j+1].cuda())
        model.reset();del warmup
        original_step=model.step;frames=[];predictions=[]
        def tracked(image):
            with torch.no_grad():
                f=original_step(image)
                things=f['local_prediction']['kept'];unknown=f['object_tokens'][0,0,things]
                # Recover the actual pre-assignment probability row from emitted logits.
                lp=f['id_logits'][0,things].float();pnew=lp[:,-1].exp();words=(lp[:,:256].amax(0)>-9999).nonzero().flatten() if len(lp) else torch.empty(0,device=lp.device,dtype=torch.long)
                oldprob=lp[:,words].softmax(-1) if len(words) else lp.new_zeros(len(lp),0)
                predictions.append(dict(ids=f['global_ids'][things].detach().cpu(),p_new=pnew.detach().cpu(),words=words.cpu(),old_prob=oldprob.cpu(),gate_threshold=model.identity.threshold))
                frames.append(f);return f
        official.diagnose_frames=lambda *args,**kwargs:dict(legacy_teacher_forced_diagnostic_omitted=1)
        tick=time.time();indices=[]
        for index in range(rank,1860,world):
            path=run/f'records/{index:05d}.json'
            if path.exists():
                old=json.loads(path.read_text());assert old['index']==index and old['status']=='COMPLETED';indices.append(index);continue
            sample=read_sample(index);ctx=sample['context_positions'];frames=[];predictions=[]
            model.reset();model.reconstruction.sp_initializer.proposals.lru.clear()
            torch.cuda.empty_cache();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();model.step=tracked
            with torch.no_grad():outputs,legacy=official.render_sample(model,sample,'cuda')
            model.step=original_step;torch.cuda.synchronize();instrumented=time.perf_counter()-start
            semantic=torch.from_numpy(sample['GT_sem'][ctx].astype(np.int64)).cuda()-1;instance=torch.from_numpy(sample['GT_ins'][ctx].astype(np.int64)).cuda()
            local=local_metrics(model,frames,semantic,instance);identity=measure(annotate(model,frames,semantic,instance),predictions,model.c.id_slots)
            modes={};perceptual.cuda()
            for mode,out in outputs.items():
                scores=[scorer.frame(out['rgb'][j].float(),sample['RGB'][j].cuda(),sample['row']['target_ids'][j]) for j in range(6)]
                with torch.no_grad():lp=perceptual(out['rgb'].float().clamp(0,1)*2-1,sample['RGB'].cuda()*2-1).flatten().cpu().tolist()
                assert len(lp)==6
                for j in range(6):scores[j]['lpips']=lp[j]
                scopes={}
                for scope,pos in [('context2',ctx),('novel4',sample['novel_positions']),('all_target6',list(range(6)))]:
                    x=scope_metrics(out['semantic'][pos],out['instance'][pos],sample['GT_sem'][pos],sample['GT_ins'][pos]);x['rgb_frames']=[scores[j] for j in pos];scopes[scope]=x
                modes[mode]=dict(scopes=scopes,void=out['void'])
            trace=run/f'traces/{index:05d}.pt';trace.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(predictions=predictions,labels=annotate(model,frames,semantic,instance)),trace)
            del frames,outputs,out;perceptual.cpu();model.reset();model.reconstruction.sp_initializer.proposals.lru.clear();gc.collect();torch.cuda.empty_cache()
            # No diagnostic callback in deployed-step measurement.
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            with torch.no_grad():
                for j in ctx:
                    f=model.step(sample['RGB'][j:j+1].cuda());del f
            torch.cuda.synchronize();performance=dict(two_context_seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),instrumented_full_window_seconds=instrumented,
                understanding_parameter_bytes=sum(p.numel()*p.element_size() for p in model.objects.parameters()),extra_persistent_history_bytes=0,LPIPS_network_on_GPU_during_step_measurement=False)
            write(path,dict(status='COMPLETED',variant=variant,index=index,scan=sample['row']['scan'],modes=modes,local=local,identity=identity,performance=performance,trace_sha256=sha(trace)))
            indices.append(index);model.reset();del sample;gc.collect()
        write(run/f'COMPLETE_rank{rank}.json',dict(passed=True,variant=variant,indices=indices,world=world,GPU=torch.cuda.get_device_name(),seconds=time.time()-tick))
    except Exception:write(run/f'FAILED_rank{rank}.json',dict(index=index,traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
