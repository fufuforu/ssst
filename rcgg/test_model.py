import torch
from rcgg.model import DEFAULTS, responsibility, Conditioning, observations
C=dict(DEFAULTS,assignment_knn=2)

def run(x,o,r=None):
    x=torch.tensor(x,dtype=torch.float32,requires_grad=True);o=torch.tensor(o,dtype=torch.float32).reshape(-1,3)
    d,g,s=responsibility(x,torch.ones(len(x)) if r is None else r,o,torch.ones(len(o)),C)
    assert torch.isfinite(d).all() and torch.isfinite(g).all()
    return x,d,g,s

def test_competition():
    _,_,_,s=run([[0,0,0],[2,0,0]],[[0,0,0]])
    assert s['weights'][0,0]>.98
    _,_,_,s=run([[0,0,0],[0,0,0]],[[0,0,0]])
    assert torch.allclose(s['weights'],torch.full((1,2),.5))
    _,_,_,a=run([[0,0,0],[2,0,0]],[[0,0,0]])
    _,_,_,b=run([[0,0,0],[0,0,0],[2,0,0]],[[0,0,0]])
    assert b['weights'][0,0]<a['weights'][0,0]
    assert torch.allclose(s['effective_weights'].sum(-1),s['reliability'])

def test_far_empty_and_plane():
    _,_,_,s=run([[100,0,0],[101,0,0]],[[0,0,0]])
    assert s['reliability'].max()<1e-6
    x,d,g,s=run([[0,0,0],[0,0,1]],[])
    (d.sum()+g.sum()+x.sum()*0).backward();assert torch.isfinite(x.grad).all() and not s['valid'].any()
    _,d,_,s=run([[0,0,0],[0,0,20]],[[-1,-1,0],[-1,1,0],[1,-1,0],[1,1,0]])
    assert d[0,4]>.5 and d[0,5]>.5 and d[0,6]==0

def test_center_gradient():
    x,d,g,s=run([[.2,0,0],[.7,.1,0]],[[0,0,0],[.4,.2,0]])
    (d.square().sum()+g.sum()).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0

def test_identity_fallback_and_learned_gradients():
    torch.manual_seed(3);m=Conditioning(12,2,dict(DEFAULTS,assignment_knn=2))
    m.scale_shift=2.;m.scale_cap=.075
    tokens=torch.randn(1,2,12,requires_grad=True);raw=torch.randn(1,2,2,10,requires_grad=True)
    pos=raw[...,:3].reshape(1,4,3);q=torch.nn.functional.normalize(raw[...,6:10].reshape(1,4,4),dim=-1)
    scale=(raw[...,3:6].reshape(1,4,3)-2).clamp(max=-2.6).exp()
    alpha=torch.randn(1,4,1,requires_grad=True)
    base=torch.cat((pos,torch.sigmoid(alpha-2),scale,q,torch.randn(1,4,12)),dim=-1)
    omega=dict(points=torch.randn(1,2,1,2,3)/4,confidence=torch.ones(1,2,1,1,2)*2,depth=torch.ones(1,2,1,1,2))
    mu=torch.zeros(1,2,3);r=torch.ones(1,2)
    out=m(base,tokens,raw,alpha,mu,r,omega)
    assert torch.equal(out,base)
    loss=(out*torch.randn_like(out)).sum();loss.backward(retain_graph=True)
    assert m.head.weight.grad.abs().sum()>0 and torch.isfinite(raw.grad).all()
    # A zero final head mathematically gives zero encoder gradient on update1.
    assert m.encoder[0].weight.grad.abs().sum()==0
    with torch.no_grad():m.head.weight.add_(-.01*m.head.weight.grad)
    m.zero_grad();m(base,tokens,raw,alpha,mu,r,omega).square().sum().backward()
    assert m.encoder[0].weight.grad.abs().sum()>0 and tokens.grad.abs().sum()>0
    omega['depth'].zero_();assert torch.equal(m(base,tokens,raw,alpha,mu,r,omega),base)

def test_observation_dedup_confidence_and_batch():
    omega=dict(points=torch.zeros(2,2,1,2,3),confidence=torch.ones(2,2,1,1,2)*100,depth=torch.ones(2,2,1,1,2))
    omega['points'][1]+=10
    samples=observations(omega,dict(mu=torch.zeros(2,2,3),config=DEFAULTS))
    assert len(samples[0][0])==1 and samples[0][1].item()==1
    assert samples[1][0][0,0]==40
    x,d,_,s=run([[40,40,40],[41,40,40]],[[40,40,40]])
    assert s['indices'][0,0]==0


def test_module_lifecycle_and_state_roundtrip():
    """Production install uses .to(); parent model recursively calls .train()."""
    m=Conditioning(12,2,DEFAULTS)
    wrapped=torch.nn.Sequential(m).to(device='cpu',dtype=torch.float64)
    assert callable(m.children) and list(m.children())
    assert all(p.dtype==torch.float64 for p in m.parameters())
    wrapped.eval();assert not m.training and not m.encoder.training
    wrapped.train();assert m.training and m.encoder.training
    wrapped.float().requires_grad_(False)
    assert all(not p.requires_grad for p in m.parameters())
    clone=Conditioning(12,2,DEFAULTS).to('cpu')
    clone.load_state_dict(m.state_dict(),strict=True)
    assert clone.child_count==2
    assert all(torch.equal(v,clone.state_dict()[k]) for k,v in m.state_dict().items())
