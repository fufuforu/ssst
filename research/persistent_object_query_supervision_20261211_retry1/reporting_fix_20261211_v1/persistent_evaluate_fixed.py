"""Causal P0-P3 evaluation using the frozen official camera/metric path."""
import gc
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def _mean(values):
    values=[float(x) for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(values)) if values else None


from evaluation_rng import rng_neutral

@rng_neutral
def evaluate(model,root,variant,step,indices,label):
    root=Path(root);sys.path[:0]=[str(root),str(root/"source"),str(root/"evaluation")]
    persistent=getattr(model.objects,'persistent_state',None)
    digest=hashlib.sha256()
    if persistent is not None:
        for name,value in persistent.state_dict().items():digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    model_digest=digest.hexdigest();prior_control=persistent.prior_control if persistent is not None else 'none'
    path=root/'evaluation'/('%s_step%03d_%s.json'%(variant,step,label))
    if path.exists():
        cached=json.loads(path.read_text())
        assert cached['status']=='COMPLETED' and cached['indices']==list(indices) and cached['updater_sha256']==model_digest and cached['prior_control']==prior_control
        return cached
    from data_adapter import read_sample
    from selected_metrics import scope_metrics,aggregate
    from rgb_metrics import RGBScorer
    from persistent_diagnostics import StateDiagnostics
    spec=importlib.util.spec_from_file_location("posu_official_eval",root/"evaluation/evaluate.py")
    official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
    from local_perceptual import load_local_lpips
    perceptual=load_local_lpips('cuda')
    scorer=RGBScorer("cuda");rows=[];original_step=model.step;model.eval()
    try:
        for index in indices:
            sample=read_sample(int(index));ctx=sample["context_positions"]
            frames=[];predictions=[];local_predictions=[]
            def tracked(image):
                out=original_step(image);frames.append(out)
                things=out["local_prediction"]["kept"]
                lp=out["id_logits"][0,things].float()
                words=(lp[:,:model.c.id_slots].amax(0)>-9999).nonzero().flatten() if len(lp) else torch.empty(0,device=lp.device,dtype=torch.long)
                old=lp[:,words].softmax(-1) if len(words) and len(lp) else lp.new_zeros(len(lp),0)
                predictions.append(dict(ids=out["global_ids"][things].detach().cpu(),
                    p_new=lp[:,-1].exp().detach().cpu(),words=words.cpu(),old_prob=old.cpu(),
                    gate_threshold=model.identity.threshold))
                support=out["query_support"][0]
                local_predictions.append(dict(time=model.time-1,
                    ids=out["global_ids"].detach().cpu().tolist(),kept=things.detach().cpu().tolist(),
                    persistent=len(support.get("persistent_ids",())),
                    matches=list(support.get("state_matches",())),
                    projected_visible=support.get("projected_visible_state_count",0),
                    membership_changed_fraction=support.get("membership_changed_anchor_fraction",0.),
                    membership_mean_abs_delta=support.get("membership_mean_abs_delta",0.),
                    state_count=len(getattr(model.objects,"persistent_state",None).memory.states)
                        if getattr(model.objects,"persistent_state",None) is not None else 0,
                    ome=out.get("ome_stats",{})))
                return out
            model.reset();model.step=tracked
            with torch.no_grad():outputs,diagnostic=official.render_sample(model,sample,"cuda")
            model.step=original_step
            sem=torch.as_tensor(sample["GT_sem"][ctx].astype(np.int64),device="cuda")-1
            ins=torch.as_tensor(sample["GT_ins"][ctx].astype(np.int64),device="cuda")
            state_diagnostics=StateDiagnostics()
            # GT is first consulted after all RGB predictions for this sample.
            for t,out in enumerate(frames):state_diagnostics.add(out,sem[t],ins[t],None)
            identity=state_diagnostics.result()
            modes={}
            for mode,out in outputs.items():
                scores=[scorer.frame(out["rgb"][j].float(),sample["RGB"][j].cuda(),sample["row"]["target_ids"][j]) for j in range(6)]
                with torch.no_grad():lp=perceptual(out["rgb"].float().clamp(0,1)*2-1,sample["RGB"].cuda()*2-1).flatten().cpu().tolist()
                for j,v in enumerate(lp):scores[j]["lpips"]=v
                scopes={}
                for scope,pos in (("context2",ctx),("novel4",sample["novel_positions"]),("all_target6",list(range(6)))):
                    metric=scope_metrics(out["semantic"][pos],out["instance"][pos],sample["GT_sem"][pos],sample["GT_ins"][pos])
                    metric["rgb_frames"]=[scores[j] for j in pos]
                    scopes[scope]=metric
                modes[mode]=dict(scopes=scopes,void=out["void"])
            stream=[]  # Long causal streams use the separately frozen 4/8/16 plan.
            rows.append(dict(index=int(index),scan=sample["row"]["scan"],modes=modes,
                identity=identity,predicted_state=local_predictions,
                causal_six_frame_stream=stream,diagnostic=diagnostic))
            model.reset();del sample,outputs,frames,predictions;gc.collect();torch.cuda.empty_cache()
        by_mode={}
        for mode in ("online","final_scene"):
            by_mode[mode]=aggregate([{"scopes":r["modes"][mode]["scopes"]} for r in rows])
        summary={"status":"COMPLETED","variant":variant,"step":step,"label":label,
                 "windows":len(rows),"indices":[r["index"] for r in rows],"updater_sha256":model_digest,"prior_control":prior_control,
                 "by_rendering_mode":by_mode,"reports":rows}
        path=root/"evaluation"/("%s_step%03d_%s.json"%(variant,step,label))
        path.parent.mkdir(parents=True,exist_ok=True)
        from report_json import write_json
        write_json(path,summary)
        return summary
    finally:
        model.step=original_step;model.reset();del perceptual,scorer;gc.collect();torch.cuda.empty_cache()


def main():
    import argparse
    from common import load
    p=argparse.ArgumentParser();p.add_argument("--branch",required=True)
    p.add_argument("--variant",choices=["P0","P1a","P1b","P2a","P2b"],required=True)
    p.add_argument("--step",type=int,default=0);p.add_argument("--label",default="free")
    p.add_argument("--indices",default=None);p.add_argument("--checkpoint");p.add_argument("--split",choices=["stageA","holdout"],default="stageA");p.add_argument("--prior-control",choices=["valid","off","shuffle"],default="valid");a=p.parse_args()
    root=Path(a.branch);sys.path[:0]=[str(root),str(root/"source"),str(root/"evaluation")]
    plan=json.loads((root/"PLAN.json").read_text())
    indices=[int(x) for x in a.indices.split(",")] if a.indices else plan["independent_holdout" if a.split=="holdout" else "validation"]["indices"]
    model=load(a.variant,"cuda",trained=False)
    if a.checkpoint:
        from persistent_checkpoint import restore
        restored_step=restore(model,a.checkpoint)
        if a.step:assert a.step==restored_step
        a.step=restored_step
    if a.step and not a.checkpoint:raise ValueError('A nonzero step requires an actual checkpoint')
    if a.variant.startswith('P2'):model.objects.persistent_state.prior_control=a.prior_control
    evaluate(model,root,a.variant,a.step,indices,a.split+'_'+a.label+'_'+a.prior_control)


if __name__=="__main__":main()
