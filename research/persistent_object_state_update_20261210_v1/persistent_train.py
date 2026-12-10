"""Isolated 500-step P1/P2/P3 training on the fixed UR fast subset."""
import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--branch",required=True)
    p.add_argument("--variant",choices=["P1","P2","P3"],required=True)
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--eval-indices",default=None)
    a=p.parse_args();root=Path(a.branch)
    sys.path[:0]=[str(root),str(root/"source"),str(root/"evaluation")]
    from common import load,frozen_hash,write
    from train import objective
    from streamid.data import SequenceDataset,move_batch
    from streamid.recipe import schedule

    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    model=load(a.variant,"cuda",trained=False);model.train()
    params=[p for p in model.objects.persistent_state.parameters() if p.requires_grad]
    assert params and all(not p.requires_grad for n,p in model.named_parameters()
                          if not n.startswith("objects.persistent_state."))
    base=frozen_hash(model)
    initial={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    optimizer=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),eps=1e-8)
    protocol=json.loads((root/"DATA_PROTOCOL.json").read_text())
    data=SequenceDataset(protocol["manifest"],"train",root/"runtime/data_cache")
    plan=json.loads((root/"PLAN.json").read_text())
    positions=plan["train"]["dataset_positions"]
    run=root/"run"/a.variant;run.mkdir(parents=True,exist_ok=True)
    milestones=(100,300,500)
    from persistent_evaluate import evaluate
    indices=[int(x) for x in a.eval_indices.split(",")] if a.eval_indices else plan["validation"]["indices"]
    if a.variant=="P1" and not (root/"evaluation/P0_step000_baseline.json").exists():
        base_model=load("P0","cuda",trained=False)
        evaluate(base_model,root,"P0",0,indices,"baseline")
        del base_model;gc.collect();torch.cuda.empty_cache()
    evaluate(model,root,a.variant,0,indices,"free")
    model.train();tick=time.time();log=run/"train.jsonl"
    try:
        for step in range(1,a.steps+1):
            position=positions[(step-1)%len(positions)]
            batch=move_batch(data[position],"cuda")
            optimizer.zero_grad(set_to_none=True)
            lr=schedule(step-1,a.steps)["lr"]
            for group in optimizer.param_groups:group["lr"]=lr
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            loss,details,_=objective(model,batch);loss.backward()
            assert all(p.grad is None for n,p in model.named_parameters() if not p.requires_grad)
            grads=[p.grad for p in params]
            assert all(g is None or torch.isfinite(g).all() for g in grads)
            active=[g for g in grads if g is not None]
            assert active and any(float(g.detach().abs().sum())>0 for g in active)
            grad=float(torch.stack([g.detach().float().square().sum() for g in active]).sum().sqrt())
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.));optimizer.step();model.reset()
            row=dict(step=step,position=position,scene=batch["metadata"]["scene"],
                loss=float(loss.detach()),details=details,gradient_l2=grad,clipped_norm=norm,
                lr=lr,seconds=time.perf_counter()-start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                GPU=torch.cuda.get_device_name(),effective_batch_size=1)
            with log.open("a",encoding="utf-8") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
            del batch,loss,details
            if step in milestones and step<=a.steps:
                assert frozen_hash(model)==base
                folder=root/"checkpoints"/a.variant/("step_%03d"%step)
                folder.mkdir(parents=True,exist_ok=True)
                payload=dict(step=step,variant=a.variant,
                    state={n:p.detach().cpu() for n,p in model.objects.persistent_state.state_dict().items()},
                    optimizer=optimizer.state_dict(),frozen_sha256=base,
                    trainable_parameters=sum(p.numel() for p in params),
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                    python_rng=random.getstate(),numpy_rng=np.random.get_state())
                tmp=folder/"checkpoint.tmp";torch.save(payload,tmp)
                try:restored=torch.load(tmp,map_location="cpu",weights_only=False)
                except TypeError:restored=torch.load(tmp,map_location="cpu")
                assert restored["step"]==step and restored["frozen_sha256"]==base
                assert all(torch.equal(v,restored["state"][k]) for k,v in payload["state"].items())
                tmp.replace(folder/"checkpoint.pt")
                model.eval();evaluate(model,root,a.variant,step,indices,"free");model.train()
        assert frozen_hash(model)==base
        changed=[n for n,p in model.named_parameters() if p.requires_grad and not torch.equal(p.detach(),initial[n])]
        assert changed
        receipt=dict(status="COMPLETED",variant=a.variant,updates=a.steps,
            milestones=[s for s in milestones if s<=a.steps],frozen_sha256=base,
            trainable_parameters=sum(p.numel() for p in params),changed_parameters=changed,
            seconds=time.time()-tick,GPU=torch.cuda.get_device_name())
        write(run/"COMPLETE.json",receipt)
    except Exception:
        import traceback
        write(run/"FAILED.json",dict(step=step,traceback=traceback.format_exc()))
        raise
    finally:
        model.reset();del model,optimizer;gc.collect();torch.cuda.empty_cache()


if __name__=="__main__":main()
