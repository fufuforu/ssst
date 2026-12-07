import os,json,traceback,hashlib,random
import numpy as np
import torch
from ria_common import ROOT,load,make_heads,write
from data_adapter import read_sample
from ria_diagnostics import compact,annotate,measure
from evaluate_ria import clear_proposal_cache

def tensor_hash(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def main():
    rank=int(os.environ.get('RANK',0));torch.cuda.set_device(int(os.environ.get('LOCAL_RANK',0)))
    torch.set_num_threads(2);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    try:
        model=load();original=model.identity;heads=make_heads(model);sample=read_sample(rank)
        torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
        reference=None;reports={}
        for variant in ['B0','B0_REPEAT']+list(heads):
            torch.manual_seed(42);np.random.seed(42);random.seed(42)
            model.identity=original if variant in ['B0','B0_REPEAT'] else heads[variant];model.identity.requires_grad_(False).eval()
            model.reset();clear_proposal_cache(model);frames=[];pred=[]
            assert not any(m.training for m in model.modules()),'Gate must use eval mode'
            def observe(m,q,current,records,cm,things,output):pred.append(compact(output,m.identity,m.memory.used))
            model.ria_observer=observe
            with torch.no_grad():
                for j in sample['context_positions']:frames.append(model.step(sample['RGB'][j:j+1].cuda()))
            row={}
            for t,f in enumerate(frames):
                for name in ['gaussians','tokens','token_membership','object_tokens','class_logits','global_ids','online_prediction']:
                    x=f[name]
                    if isinstance(x,dict):
                        for k,v in x.items():
                            if torch.is_tensor(v):row[f'{t}/{name}/{k}']=tensor_hash(v)
                    else:row[f'{t}/{name}']=tensor_hash(x)
                row[f'{t}/scene_rgb']=tensor_hash(f['online_render']['rgb'])
            if reference is None:reference=row
            else:assert row==reference,(variant,[k for k in row if row[k]!=reference[k]])
            sem=torch.from_numpy(sample['GT_sem'].astype('int64')).cuda()-1;ins=torch.from_numpy(sample['GT_ins'].astype('int64')).cuda();ctx=sample['context_positions']
            diagnostic=measure(annotate(model,frames,sem[ctx],ins[ctx]),pred,model.c.id_slots)
            reports[variant]=dict(exact_baseline_outputs=True,diagnostic=diagnostic)
            del frames;model.reset()
        write(ROOT/'validation'/f'GPU_RUNTIME_rank{rank}.json',dict(passed=True,rank=rank,GPU=torch.cuda.get_device_name(),variants=reports,strict_checkpoint=True,pre_OME_causal=True,deterministic_algorithms=True,cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),B0_repeat_control=True))
    except Exception:
        write(ROOT/'validation'/f'FAILED_GPU_RUNTIME_rank{rank}.json',dict(traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
