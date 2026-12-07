import os,sys,time,json,traceback,random,hashlib
from pathlib import Path
import numpy as np
import torch
from ria_common import ROOT,VARIANTS,load,make_heads,write
from ria_diagnostics import compact,annotate,measure
from data_adapter import read_sample
import evaluate as official
from selected_metrics import scope_metrics
from rgb_metrics import RGBScorer

def clear_proposal_cache(model):
    model.reconstruction.sp_initializer.proposals.lru.clear()

def diagnostic_wrapper(model,frames,semantic,instance):
    # The inherited teacher-forced diagnostic is SEMANTIC ONLY; label it explicitly.
    if hasattr(model.identity,'variant'):
        # ExplicitIdentity.training_clip is unchanged; no geometry in this legacy field.
        pass
    from streamid.diagnostics import diagnose_frames
    return diagnose_frames(model,frames,semantic,instance)

def main():
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(local);torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    model=load();baseline=model.identity;heads=make_heads(model,trained=True);scorer=RGBScorer('cuda')
    all_head_bytes=sum(p.numel()*p.element_size() for h in [baseline]+list(heads.values()) for p in h.parameters())
    index=None;run=ROOT/'evaluation/run';run.mkdir(exist_ok=True)
    assert not (run/'COMPLETE.json').exists()
    official.diagnose_frames=diagnostic_wrapper
    try:
        # Equal cold/warm conditions: initialize SAM on a common warmup for every arm.
        sample=read_sample(0)
        for v in ['B0']+VARIANTS:
            model.identity=baseline if v=='B0' else heads[v];clear_proposal_cache(model);model.reset()
            with torch.no_grad():[model.step(sample['RGB'][j:j+1].cuda()) for j in sample['context_positions']]
        model.reset()
        for index in range(rank,1860,world):
            if (run/f'records/{index:05d}.json').exists():
                old=json.loads((run/f'records/{index:05d}.json').read_text());assert old['index']==index and old['status']=='COMPLETED';continue
            sample=read_sample(index);sem=torch.from_numpy(sample['GT_sem'].astype(np.int64)).cuda()-1;inst=torch.from_numpy(sample['GT_ins'].astype(np.int64)).cuda()
            ctx=sample['context_positions'];fixed={v:[] for v in ['B0']+VARIANTS}
            # All heads query IDENTICAL B0 proposals, semantic history and pre-OME scene.
            def observer(m,q,current,records,cm,things,output):
                fixed['B0'].append(compact(output,baseline,m.memory.used))
                for v,h in heads.items():
                    pred=h.runtime_scene(q,m.memory,current,records,cm,m.ome)
                    fixed[v].append(compact(pred,h,m.memory.used))
            model.identity=baseline;model.ria_observer=observer;model.reset();clear_proposal_cache(model)
            with torch.no_grad():frames=[model.step(sample['RGB'][j:j+1].cuda()) for j in ctx]
            model.ria_observer=None
            labels=annotate(model,frames,sem[ctx],inst[ctx]);fixed_metrics={v:measure(labels,ps,model.c.id_slots) for v,ps in fixed.items()}
            del frames
            trace=dict(fixed_predictions=fixed,fixed_labels=labels,closed={})
            modes={};closed={};performance={}
            # Cyclic Latin order balances allocator and runtime order across arms.
            variants=['B0']+VARIANTS;order=variants[index%5:]+variants[:index%5]
            for v in order:
                model.identity=baseline if v=='B0' else heads[v];model.reset();clear_proposal_cache(model)
                torch.cuda.empty_cache();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                predictions=[];frame_rows=[];step_seconds=[]
                def own_observer(m,q,current,records,cm,things,output):predictions.append(compact(output,m.identity,m.memory.used))
                model.ria_observer=own_observer
                # Keep association diagnostics out of official legacy semantic-only diagnostic.
                original_step=model.step
                def tracked_step(image):
                    torch.cuda.synchronize();tick=time.perf_counter();f=original_step(image);torch.cuda.synchronize();step_seconds.append(time.perf_counter()-tick);frame_rows.append(f);return f
                model.step=tracked_step
                with torch.no_grad():outputs,legacy=official.render_sample(model,sample,'cuda')
                model.step=original_step;model.ria_observer=None;torch.cuda.synchronize()
                peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved();elapsed=time.perf_counter()-start
                labels=annotate(model,frame_rows,sem[ctx],inst[ctx]);closed[v]=measure(labels,predictions,model.c.id_slots)
                trace['closed'][v]=dict(labels=labels,predictions=predictions)
                performance[v]=dict(instrumented_context_step_seconds=sum(step_seconds),instrumented_full_window_seconds=elapsed,instrumented_peak_allocated_bytes=peak,instrumented_peak_reserved_bytes=reserved,
                    extra_history_token_bytes=0,identity_parameter_bytes=sum(p.numel()*p.element_size() for p in model.identity.parameters()))
                mode_rows={}
                for mode,out in outputs.items():
                    scores=[scorer.frame(out['rgb'][j].float(),sample['RGB'][j].cuda(),sample['row']['target_ids'][j]) for j in range(6)]
                    scopes={}
                    for name,pos in [('context2',ctx),('novel4',sample['novel_positions']),('all_target6',list(range(6)))]:
                        s=scope_metrics(out['semantic'][pos],out['instance'][pos],sample['GT_sem'][pos],sample['GT_ins'][pos]);s['rgb_frames']=[scores[j] for j in pos];scopes[name]=s
                    dest=run/f'predictions/{v}/{mode}/{index:05d}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
                    if dest.exists():raise RuntimeError('Orphan prediction: inspect before retry '+str(dest))
                    np.savez_compressed(dest,semantic=out['semantic'],instance=out['instance'],target=np.array(sample['row']['target_ids']))
                    mode_rows[mode]=dict(scopes=scopes,void=out['void'],prediction_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
                modes[v]=mode_rows;del frame_rows,outputs;model.reset()
                # Authentic deployed step: observer OFF; identical proposal-cache policy.
                clear_proposal_cache(model);torch.cuda.empty_cache();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
                with torch.no_grad():
                    for j in ctx:
                        f=model.step(sample['RGB'][j:j+1].cuda());del f
                torch.cuda.synchronize()
                performance[v].update(context_step_seconds=time.perf_counter()-tick,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                performance[v]['inactive_head_bytes']=all_head_bytes-performance[v]['identity_parameter_bytes']
                performance[v]['deployment_peak_allocated_estimate_bytes']=performance[v]['peak_allocated_bytes']-performance[v]['inactive_head_bytes']
                model.reset()
            dest=run/f'traces/{index:05d}.pt';dest.parent.mkdir(parents=True,exist_ok=True);torch.save(trace,dest)
            write(run/f'records/{index:05d}.json',dict(status='COMPLETED',index=index,scan=sample['row']['scan'],modes=modes,fixed=fixed_metrics,closed=closed,performance=performance,trace_sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
        write(run/f'COMPLETE_rank{rank}.json',dict(passed=True,indices=list(range(rank,1860,world)),world=world,GPU=torch.cuda.get_device_name()))
    except Exception:
        write(run/f'FAILED_rank{rank}.json',dict(index=index,traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
