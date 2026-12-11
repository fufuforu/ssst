"""Single-GPU 500-update paired experiment; gated, resumable and bounded."""
import argparse,gc,json,sys,time,traceback
from pathlib import Path
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True);p.add_argument('--variant',choices=['P1a','P1b','P2a','P2b'],required=True)
    p.add_argument('--resume');a=p.parse_args();root=Path(a.branch)
    sys.path[:0]=[str(root),str(root/'source'),str(root/'evaluation')]
    from common import load,frozen_hash,write
    from train import objective
    from streamid.data import SequenceDataset,move_batch
    from streamid.recipe import schedule
    from persistent_checkpoint import save,restore
    from persistent_evaluate import evaluate
    gate=json.loads((root/'gates'/(a.variant+'_GPU_GATE.json')).read_text());assert gate['status']=='GATE_PASSED'
    if a.variant.startswith('P2'):
        paired='P1'+a.variant[-1];assert json.loads((root/'run'/paired/'COMPLETE.json').read_text())['status']=='COMPLETED'
    run=root/'run'/a.variant;run.mkdir(parents=True,exist_ok=True)
    if (run/'COMPLETE.json').exists():raise RuntimeError('Completed run retained; do not repeat training')
    if (run/'STARTED.json').exists() and not a.resume:raise RuntimeError('Existing run requires explicit checkpoint resume')
    baseline_receipt=root/'evaluation/BASELINE_COMPLETE.json'
    if not baseline_receipt.exists():
        baseline=load('P0','cuda',trained=False)
        frozen_plan=json.loads((root/'PLAN.json').read_text())
        evaluate(baseline,root,'P0',0,frozen_plan['validation']['indices'],'stageA_valid')
        evaluate(baseline,root,'P0',0,frozen_plan['independent_holdout']['indices'],'holdout_valid')
        from persistent_sequence_evaluate import evaluate_sequences
        evaluate_sequences(baseline,root,'P0',0)
        write(baseline_receipt,dict(status='COMPLETED',variant='P0',step=0,stageA_windows=48,holdout_windows=12))
        del baseline;gc.collect();torch.cuda.empty_cache()
    model=load(a.variant,'cuda',trained=False);params=[v for v in model.parameters() if v.requires_grad]
    assert params and all(n.startswith('objects.persistent_state.') for n,v in model.named_parameters() if v.requires_grad)
    base=frozen_hash(model);assert base==gate['frozen_sha256']
    optimizer=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),eps=1e-8,weight_decay=.05)
    step=restore(model,a.resume,optimizer,rng=True) if a.resume else 0
    assert 0<=step<=500
    checkpoint=Path(a.resume) if a.resume else None
    log=run/(('train_resume_step%03d_%d.jsonl'%(step,time.time_ns())) if a.resume else 'train.jsonl')
    plan=json.loads((root/'PLAN.json').read_text());positions=plan['train']['dataset_positions']
    protocol=json.loads((root/'DATA_PROTOCOL.json').read_text());data=SequenceDataset(protocol['manifest'],'train',root/'runtime/data_cache')
    write(run/'STARTED.json',dict(status='RUNNING',variant=a.variant,budget=500,resume_step=step,frozen_sha256=base,trainable_parameters=sum(v.numel() for v in params)))
    tick=time.time()
    try:
        if step==0:
            evaluate(model,root,a.variant,0,plan['validation']['indices'],'stageA_valid')
        elif step in (100,300,500):
            evaluate(model,root,a.variant,step,plan['validation']['indices'],'stageA_valid')
        for step in range(step+1,501):
            model.train();optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:group['lr']=schedule(step-1,500)['lr']
            batch=move_batch(data[positions[(step-1)%len(positions)]],'cuda')
            loss,details,result=objective(model,batch);loss.backward()
            grads=[v.grad for v in params if v.grad is not None]
            assert grads and all(torch.isfinite(v).all() for v in grads) and any(v.abs().sum()>0 for v in grads)
            assert all(v.grad is None for v in model.parameters() if not v.requires_grad)
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.));optimizer.step();model.reset()
            with log.open('a') as f:f.write(json.dumps(dict(step=step,loss=float(loss.detach()),gradient_norm=norm,details=details),allow_nan=False)+'\n')
            del batch,loss,details,result
            if step in (100,300,500):
                checkpoint=save(model,optimizer,root/'checkpoints'/a.variant/('step_%03d.pt'%step),step,a.variant,base)
                model.eval();evaluate(model,root,a.variant,step,plan['validation']['indices'],'stageA_valid')
        # Holdout is fixed, all outcomes retained. No positive-result selection.
        evaluate(model,root,a.variant,500,plan['independent_holdout']['indices'],'holdout_valid')
        if a.variant.startswith('P2'):
            for control in ('off','shuffle'):
                model.objects.persistent_state.prior_control=control
                for split,key in (('stageA','validation'),('holdout','independent_holdout')):evaluate(model,root,a.variant,500,plan[key]['indices'],split+'_'+control)
            model.objects.persistent_state.prior_control='valid'
        from persistent_sequence_evaluate import evaluate_sequences
        evaluate_sequences(model,root,a.variant,500)
        assert frozen_hash(model)==base
        write(run/'COMPLETE.json',dict(status='COMPLETED',variant=a.variant,updates=500,checkpoint=str(checkpoint),frozen_sha256=base,seconds=time.time()-tick,holdout_windows=12,stageA_windows=48))
    except Exception:
        write(run/'FAILED.json',dict(step=step,traceback=traceback.format_exc()));raise
    finally:model.reset();gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
