from pathlib import Path
import os,sys,json
import torch
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
from validate_frozen import contract
from streamid.config import Config
from streamid.verify_ome import decoder,record
from streamid.retokenization import support_anchors

def main():
    device=sys.argv[1] if len(sys.argv)>1 else 'cpu'
    torch.set_num_threads(2);torch.manual_seed(42)
    # Evaluate the old median on CPU, including ties, signed zero and unequal
    # values. The production stable sort returns only the needed exact value.
    samples=torch.cat((torch.randn(3000,3),torch.tensor([[0.,0.,0.],[1.,1.,2.],[2.,1.,1.],[0.,-0.,1.],[1e-8,1e8,1.]])))
    expected=samples.median(-1).values
    torch.use_deterministic_algorithms(True)
    actual=samples.to(device).sort(dim=-1,stable=True).values[...,1].cpu()
    assert torch.equal(actual,expected)
    c=Config(reconstruction_dim=32,ome_dim=24,ome_group_dim=16,ome_rope_pairs_per_axis=4,id_slots=8,children=4)
    d=decoder(c,device);src=record(c,[0,0,0,0,0,0],device,d)
    outputs=[]
    for _ in range(2):outputs.append((support_anchors(src,4),support_anchors(src,None)))
    for a,b in zip(*outputs):
        assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1]) and a[2]==b[2]
    frozen=contract(device)
    report=dict(passed=True,device=device,deterministic_algorithms=True,median_value_exact_CPU_reference=True,median_cases=len(samples),fixed_and_dynamic_support_repeat_bitwise_equal=True,frozen_decoder_backward_contract=frozen,old_parameter_freezing_unchanged=True)
    (R/'validation'/('DETERMINISTIC_SUPPORT_'+device.upper()+'.json')).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
