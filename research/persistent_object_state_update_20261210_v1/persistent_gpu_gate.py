"""3-step frozen-backbone gate for P1/P2/P3; no long training."""
import argparse
import gc
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", required=True)
    parser.add_argument("--variant", choices=["P1", "P2", "P3"], required=True)
    parser.add_argument("--positions", default="0,4,168")
    args = parser.parse_args()
    root = Path(args.branch)
    sys.path[:0] = [str(root), str(root/"source"), str(root/"evaluation")]
    from common import load, frozen_hash
    from train import objective
    from streamid.data import SequenceDataset, move_batch

    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    model = load(args.variant, "cuda", trained=False)
    params = [p for p in model.objects.persistent_state.parameters() if p.requires_grad]
    assert params and all(p.requires_grad for p in model.objects.persistent_state.parameters())
    assert all(not p.requires_grad for n,p in model.named_parameters()
               if not n.startswith("objects.persistent_state."))
    base_hash = frozen_hash(model)
    initial={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=.01)
    protocol = json.loads((root/"DATA_PROTOCOL.json").read_text())
    dataset = SequenceDataset(protocol["manifest"], "train", root/"runtime/data_cache")
    rows=[]
    for step, position in enumerate([int(x) for x in args.positions.split(",")], 1):
        batch = move_batch(dataset[position], "cuda")
        optimizer.zero_grad(set_to_none=True)
        loss, details, _ = objective(model, batch)
        loss.backward()
        grads=[p.grad for p in params]
        assert all(g is None or torch.isfinite(g).all() for g in grads)
        active=[g for g in grads if g is not None]
        assert active and any(float(g.detach().abs().sum())>0 for g in active)
        norm=float(torch.stack([g.detach().float().square().sum() for g in active]).sum().sqrt())
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step();model.reset()
        rows.append(dict(step=step,position=position,loss=float(loss.detach()),gradient_l2=norm))
        del batch,loss,details
    assert frozen_hash(model)==base_hash
    changed=[n for n,p in model.named_parameters() if p.requires_grad and not torch.equal(p.detach(),initial[n])]
    assert changed
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters() if not p.requires_grad)
    model.eval();model.reset()
    sample=dataset[0]
    rgb=sample["inputs"]["images"][:2].cuda()
    with torch.no_grad():
        outputs=[model.step(rgb[i:i+1]) for i in range(2)]
    state={n:p.detach().cpu() for n,p in model.objects.persistent_state.state_dict().items()}
    roundtrip=root/"gates"/(args.variant+"_roundtrip.pt")
    roundtrip.parent.mkdir(parents=True,exist_ok=True)
    torch.save(state,roundtrip)
    loaded=torch.load(roundtrip,map_location="cpu",weights_only=True)
    assert all(torch.equal(v,loaded[k]) for k,v in state.items())
    report=dict(status="GATE_PASSED",variant=args.variant,steps=rows,
        trainable_parameters=sum(p.numel() for p in params),original_frozen=True,
        original_sha256=base_hash,updated_parameters=changed,
        free_running_rgb_only=True,frames=len(outputs),
        IDs=[x["global_ids"].detach().cpu().tolist() for x in outputs],
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        checkpoint_roundtrip=True,GPU=torch.cuda.get_device_name())
    target=root/"gates"/(args.variant+"_GPU_GATE.json")
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2)+"\n")
    model.reset();del model,optimizer;gc.collect();torch.cuda.empty_cache()
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
