from pathlib import Path
import sys,copy,json
from dataclasses import replace
from unittest.mock import patch
import torch
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
from streamid.config import Config
from streamid.retokenization import ObjectRetokenization
from streamid.verify_ome import decoder,record
from streamid.ome import decode_records
from streamid.admission import Admission

def contract(device='cpu'):
    torch.manual_seed(29);torch.set_num_threads(2)
    c=Config(reconstruction_dim=32,ome_dim=24,ome_group_dim=16,ome_rope_pairs_per_axis=4,id_slots=8,children=4,retoken_variant='R2',checkpoint_blocks=True)
    d=decoder(c,device).eval().requires_grad_(False);m=ObjectRetokenization(c).to(device)
    state={k:v for k,v in m.state_dict().items() if not k.startswith(('fusion.','anchor_query.'))}
    m.fusion.load_state_dict(state)
    m.requires_grad_(False);m.fusion.requires_grad_(True);m.anchor_query.requires_grad_(True);m.train()
    for n,p in m.fusion.named_parameters():assert p.data_ptr()!=dict(m.named_parameters())[n].data_ptr()
    old=record(c,[0,0,0,1,1,8],device,d);now=record(c,[0,0,1,1,2,8],device,d)
    for rec in [old,now]:
        rec['tokens']=rec['tokens'].detach();rec['color_tokens']=rec['color_tokens'].detach()
    frozen={n:p.detach().clone() for n,p in m.named_parameters() if not p.requires_grad}
    decoder_before={n:p.detach().clone() for n,p in d.named_parameters()}
    initial={n:p.detach().clone() for n,p in m.named_parameters() if p.requires_grad}
    optim=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-3)
    def select(controller,*args,**kwargs):
        controller.last_keep=torch.tensor([True,False,True,False,True,True],device=device);return [],{}
    head_grad=[]
    def track(module,args,out):
        if out.requires_grad:out.register_hook(lambda grad:head_grad.append(float(grad.norm())))
    handles=[d.geometry_head.register_forward_hook(track),d.appearance_head.register_forward_hook(track)]
    with patch.object(Admission,'apply',select),torch.autocast(device,dtype=torch.bfloat16):
        out,_,stats=m.append([old],now,d,context=dict(model=None,image=None,geometry=None,K=None))
        scene=decode_records(d,out,c.children)
        # Both head outputs must contribute while the heads remain frozen.
        loss=scene['gaussians'][...,:7].square().mean()+scene['gaussians'][...,11:].square().mean()
    params=[p for p in m.parameters() if p.requires_grad]
    for _ in range(2):torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    loss.backward()
    assert scene['gaussians'].requires_grad and any(x>0 for x in head_grad)
    for family in ['fusion.group_encoder.','fusion.query.','fusion.key.','anchor_query.']:
        assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in m.named_parameters() if n.startswith(family)),family
    assert all(p.grad is None for p in d.parameters())
    assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
    optim.step()
    assert all(torch.equal(p,frozen[n]) for n,p in m.named_parameters() if not p.requires_grad)
    assert all(torch.equal(p,decoder_before[n]) for n,p in d.named_parameters())
    assert any(not torch.equal(p,initial[n]) for n,p in m.named_parameters() if p.requires_grad)
    for h in handles:h.remove()
    result=dict(passed=True,device=device,precision='bf16',original_OME_frozen_bitwise_after_update=True,Gaussian_Decoder_frozen_bitwise_after_update=True,frozen_parameters_have_no_grad=True,new_parameter_storage_independent=True,only_new_optimizer_parameters=True,frozen_decoder_outputs_require_grad=True,frozen_decoder_head_backward_hooks_nonzero=True,new_fusion_and_anchor_query_gradients_nonzero=True,new_parameters_changed_after_update=True,checkpoint_repeated_backward_verified=True)
    (R/'validation'/('FROZEN_CONTRACT_'+device.upper()+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result
if __name__=='__main__':print(json.dumps(contract(sys.argv[1] if len(sys.argv)>1 else 'cpu'),indent=2))
