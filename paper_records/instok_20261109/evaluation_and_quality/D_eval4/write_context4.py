from scripts.export_object_locus_v3_set_official import assemble_panoptic, _official_semantic, _save_packed
from pathlib import Path
import json
import torch
from PIL import Image

def write_official_pair(out, batch, window, root, *, target_frames="all", diagnostics_root=None,
                        eligible_override=None, score_multiplier=None):
    root = Path(root)
    scene = str(window["scene"])
    context = [int(x) for x in window["context"]]
    frame_ids = [int(x) for x in batch["frame_ids"][0].cpu().tolist()]
    if frame_ids[:len(context)] != context:
        raise RuntimeError("V2 official export context frame mismatch")
    target_indices = (list(range(len(frame_ids))) if target_frames == "all" else
                      [i for i, f in enumerate(frame_ids) if f in set(map(int, window["novel"]))])
    sem, ins, raw_sem = assemble_panoptic(out, eligible_override=eligible_override)
    pclass = out["p_class"][0]
    n=len(pclass)
    class_prob, cls0 = pclass[:, :18].max(-1)
    eligible = (pclass.argmax(-1) != 18) & (class_prob >= 0.05)
    if eligible_override is None and 'instance_eligible' in out:eligible=eligible & out['instance_eligible']
    if eligible_override is not None:
        eligible = eligible_override.to(eligible.device)
    if score_multiplier is not None:
        if score_multiplier.shape != class_prob.shape or not torch.isfinite(score_multiplier).all():
            raise ValueError('invalid ranking multiplier')
        if bool(((score_multiplier < 0) | (score_multiplier > 1)).any()):
            raise ValueError('quality multiplier outside0..1')
    membership = out["region_mass"][0]
    def rows(indices):
        result = []
        for q in range(n):
            if not bool(eligible[q]):
                continue
            assigned = torch.cat([(ins[i] == q + 1).reshape(-1) for i in indices])
            if not bool(assigned.any()):
                continue
            probs = torch.cat([membership[i, q].reshape(-1) for i in indices])
            score = float(class_prob[q] * probs[assigned].mean())
            if score_multiplier is not None:
                score *= float(score_multiplier[q])
            result.append({"id": q + 1, "label_id": int(cls0[q]) + 3, "score": score})
        return result
    pair_dir = root / (f"{scene}_context" + "_".join(map(str, context)))
    per_scope = {"context": rows(list(range(len(context)))), "target": rows(target_indices)}
    for split in ("context", "target"):
        (pair_dir / f"{split}_seg_pred").mkdir(parents=True, exist_ok=True)
        (pair_dir / f"{split}_seg_gt").mkdir(parents=True, exist_ok=True)
        (pair_dir / f"{split}_seg_pred" / "pred.json").write_text(
            json.dumps(per_scope[split], indent=2) + "\n")
    writes = [(i, "context") for i in range(len(context))] + [(i, "target") for i in target_indices]
    gt_sem_all, gt_ins_all = batch["semantic_label_all"][0], batch["instance_label_all"][0]
    for i, split in writes:
        frame = frame_ids[i]
        _save_packed(pair_dir / f"{split}_seg_pred" / f"{scene}_pred{frame}.png", sem[i], ins[i])
        valid = (gt_sem_all[i] >= 0) & (gt_sem_all[i] <= 19)
        gt_ins = torch.where(valid & (gt_sem_all[i] >= 2), gt_ins_all[i], 0)
        _save_packed(pair_dir / f"{split}_seg_gt" / f"{scene}_gt{frame}.png",
                     torch.where(valid, gt_sem_all[i], 20), gt_ins)
        if diagnostics_root is not None:
            d = Path(diagnostics_root) / f"{scene}_context{'_'.join(map(str, context))}"
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray((out["render"]["images_pred"][0, i].detach().cpu().permute(1,2,0).clamp(0,1).numpy()*255).astype(np.uint8)).save(d / f"rgb_pred_{frame}.png")
    return {"scene": scene, "context": context, "frame_ids": frame_ids,
            "context_frames": frame_ids[:len(context)], "target_frames": [frame_ids[i] for i in target_indices],
            "target_set": target_frames, "pred_segments": per_scope,
            "semantic_panoptic_difference_fraction": float((sem != raw_sem).float().mean())}

