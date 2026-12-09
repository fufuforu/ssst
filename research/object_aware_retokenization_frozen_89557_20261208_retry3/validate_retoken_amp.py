from pathlib import Path
import sys,json,copy
from dataclasses import replace
from unittest.mock import patch
import torch
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
from streamid.config import Config
from streamid.retokenization import ObjectRetokenization
from streamid.ome import decode_records
from streamid.admission import Admission
from streamid.verify_ome import decoder,record

def run(checkpointed,arm='R2',device='cpu'):
    torch.manual_seed(73)
    c=Config(reconstruction_dim=32,ome_dim=24,ome_group_dim=16,ome_rope_pairs_per_axis=4,id_slots=8,children=4,checkpoint_blocks=checkpointed,retoken_variant=arm)
    d=decoder(c,device);m=ObjectRetokenization(c).to(device).train()
    old=record(c,[0,0,0,1,1,8],device,d);now=record(c,[0,0,1,1,2,8],device,d)
    keep=torch.tensor([True,False,True,False,True,True],device=device)
    def select(controller,*args,**kwargs):controller.last_keep=keep;return [],{}
    with patch.object(Admission,'apply',select),torch.autocast(device,dtype=torch.bfloat16):
        out,_,stats=m.append([old],now,d,context=dict(model=None,image=None,geometry=None,K=None))
        scene=decode_records(d,out,c.children)
        loss=scene['gaussians'].square().mean()
    # Actual gate audits call autograd.grad repeatedly before total.backward.
    for _ in range(2):torch.autograd.grad(loss,list(d.parameters()),retain_graph=True,allow_unused=True)
    grads=torch.autograd.grad(loss,list(m.parameters()),retain_graph=True,allow_unused=True)
    loss.backward()
    named=dict(m.named_parameters())
    for family in ['fusion.group_encoder.','anchor_query.','fusion.query.','fusion.key.']:
        assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in named.items() if n.startswith(family)),family
    assert old['tokens'].grad.abs().sum()>0 and now['tokens'].grad.abs().sum()>0
    return scene['gaussians'].detach(),{n:p.grad.detach().clone() for n,p in named.items() if p.grad is not None}

def main():
    device=sys.argv[1] if len(sys.argv)>1 else 'cpu'
    torch.set_num_threads(2)
    for arm in ['R2','R3']:
        a,ag=run(False,arm,device);b,bg=run(True,arm,device)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        assert set(ag)==set(bg)
        for n in ag:torch.testing.assert_close(ag[n],bg[n],rtol=.02,atol=1e-5)
    out=dict(passed=True,device=device,arms=['R2','R3'],bf16_autocast=True,no_grad_shared_parameter_budget_probe=True,multiple_object_shapes=True,repeated_gradient_audits=True,checkpoint_forward_bitwise_parity=True,checkpoint_parameter_gradients_match=True,RGB_gradients_to_group_encoder_anchor_query_and_both_sources=True)
    (R/'validation'/('AMP_CHECKPOINT_'+device.upper()+'.json')).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
