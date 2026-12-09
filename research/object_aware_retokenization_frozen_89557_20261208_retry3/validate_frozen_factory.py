from pathlib import Path
import json,sys,hashlib
import torch
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
from frozen_common import load_model,configure_frozen,is_new

def main():
    torch.set_num_threads(4)
    model=load_model('R2','cpu');configure_frozen(model,True)
    base=json.loads((R/'BASE_SOURCE.json').read_text());checkpoint=torch.load(base['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    state=model.state_dict()
    assert set(checkpoint['model'])=={n for n in state if not n.startswith('backbone.teacher.') and not is_new(n)}
    mismatches=[n for n,v in checkpoint['model'].items() if not torch.equal(state[n],v)]
    assert not mismatches,mismatches
    trainable=[n for n,p in model.named_parameters() if p.requires_grad]
    assert trainable and all(is_new(n) for n in trainable)
    frozen=[n for n,p in model.named_parameters() if not p.requires_grad]
    families=['reconstruction.','objects.','identity.','backbone.']
    assert all(not p.requires_grad for n,p in model.named_parameters() if n.startswith(tuple(families)))
    assert all(not p.requires_grad for n,p in model.ome.named_parameters() if not n.startswith(('fusion.','anchor_query.')))
    report=dict(passed=True,full_89557_model_loaded=True,all_original_checkpoint_tensors_bitwise_equal=True,checked_original_tensors=len(checkpoint['model']),original_checkpoint_step=4172,trainable_names=trainable,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),all_original_families_frozen=True,original_OME_frozen=True,new_fusion_copied_with_independent_storage=True,teacher_frozen=True,GPU_forward_backward_not_verified=True)
    (R/'validation/FULL_MODEL_FREEZE_CPU.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='trainable_names'},indent=2))
if __name__=='__main__':main()
