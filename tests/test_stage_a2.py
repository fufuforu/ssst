"""Scientific invariances and inference guards, without requiring CUDA."""
import numpy as np
import torch
from torch import nn
from types import SimpleNamespace
from stagea2.metrics import plane,structure
from stagea2.statistics import regression,matched,probe
from stagea2.controls import ControlledLocal,ARMS

class Native(nn.Module):
    def __init__(self):
        super().__init__();self.non_rgb_activation_head=nn.Module();h=self.non_rgb_activation_head
        h.deconv=nn.Linear(8,640);h.scale_shift=3.;h.scale_cap=.075;self.post_rgb_delta_head=nn.Linear(8,832)
    def _activate_post_output(self,app):return app[:,:12].sigmoid(),(app[:,12:13]-2).sigmoid()

def test_initial_render_state_and_matched_rank():
    torch.manual_seed(42);native=Native().requires_grad_(False);q=torch.randn(1,8);mu=torch.randn(1,3);radius=torch.ones(1)
    objects={k:ControlledLocal(native,q,q,mu,radius,**v) for k,v in ARMS.items()}
    base=objects['K64']()
    for key in ['D0_single64','D1_independent64','S_shared64','R64']:torch.testing.assert_close(objects[key](),base)
    counts={k:sum(p.numel() for p in m.parameters() if p.requires_grad) for k,m in objects.items()}
    assert counts['K64']==1472 and counts['G96_full']==2208
    assert len({counts[k] for k in ['D0_single64','D1_independent64','D2_single96','D3_independent96','S_shared64']})==1
    a=objects['D0_single64'];b=objects['S_shared64']
    for model in [a,b]:
        opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.001)
        for _ in range(3):opt.zero_grad();loss=model().square().mean();loss.backward();opt.step()
    torch.testing.assert_close(a(),b())
    assert torch.linalg.matrix_rank(objects['G96_matched'].expansion)==64

def test_planar_geometry_rotation_invariant():
    rng=np.random.default_rng(1);p=np.column_stack([rng.normal(size=(100,2)),np.zeros(100)])
    q=np.linalg.qr(rng.normal(size=(3,3)))[0];e,_,_=plane(p);er,_,_=plane(p@q+12)
    np.testing.assert_allclose(e,er,atol=1e-12)
    n=np.tile([0,0,1.],(100,1));m=structure(p,np.ones(100),n,np.ones(100),np.ones(100))
    assert m['normal_diversity']<1e-10 and m['plane_residual_fraction']<1e-10

def test_rooms_not_tokens_and_no_cross_room_matching():
    rows=[];rng=np.random.default_rng(2)
    for room in range(4):
        for i in range(6):
            x=float(rng.normal());rows.append(dict(id=f'{room}/{i}',room=str(room),x=x,z=float(rng.normal()),y=2*x+room,relative_gain=x,delta_T=x,delta_G=0))
    r=regression(rows,'x','y',['z'],nboot=50);assert r['rooms']==4 and r['coefficient_per_sd']>0
    m=matched(rows,'x','y',['z']);assert all(p['high'].split('/')[0]==p['low'].split('/')[0] for p in m['pairs'])
    p=probe(rows,['x']);assert len(p['predictions'])==24

def test_organized_normals_do_not_invent_geometry_in_holes():
    from stagea2.run_controls import dense_description
    y,x=torch.meshgrid(torch.arange(12),torch.arange(12),indexing='ij')
    p=torch.stack([x.float()*.01,y.float()*.01,torch.ones_like(x).float()],-1)[None,None]
    d=torch.ones(1,1,1,12,12);w=torch.ones_like(d)
    r=dense_description(p,d,w);assert r['normal_diversity']<1e-8 and r['valid_pixels']==100
    d[:]=0;r=dense_description(p,d,w);assert r['status']=='insufficient_visible_geometry'
