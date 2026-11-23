"""Output-preserving copied-condition controls; equal scalar count != equal function space."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from stagea.local_probe import split_alpha_from_logit

class ControlledLocal(nn.Module):
    def __init__(self,native,qg,qa,mu,radius,*,count=64,latent='none',matched_residual=False,reallocate=None):
        super().__init__();self.native=native;self.count=count;self.latent=latent
        self.register_buffer('qg0',qg.detach().clone());self.register_buffer('qa0',qa.detach().clone());self.register_buffer('mu',mu.detach().clone());self.register_buffer('radius',radius.detach().clone())
        self.register_buffer('slots',torch.arange(count,device=qg.device)%64)
        if latent in ['single','shared']:
            self.dg=nn.Parameter(torch.zeros_like(qg));self.da=nn.Parameter(torch.zeros_like(qa))
        elif latent=='independent_half':
            assert qg.shape[-1]%2==0
            self.dg=nn.Parameter(qg.new_zeros(2,qg.shape[-1]//2));self.da=nn.Parameter(qa.new_zeros(2,qa.shape[-1]//2))
        elif latent!='none':raise ValueError(latent)
        nfree=64 if matched_residual else count
        self.residual=nn.Parameter(qg.new_zeros(nfree,23))
        if nfree==count:matrix=torch.eye(count,device=qg.device)
        else:
            # Fixed orthonormal basis; same number of scalar freedoms, different
            # accessible functions. This is a budget sensitivity control only.
            gen=torch.Generator(device='cpu').manual_seed(20261123)
            matrix=torch.linalg.qr(torch.randn(count,nfree,generator=gen),mode='reduced').Q.to(qg.device)
        self.register_buffer('expansion',matrix)
        layout=qg.new_zeros(count,3)
        if reallocate is not None:layout.copy_(reallocate)
        self.register_buffer('layout',layout)
    def forward(self):
        qg=self.qg0;qa=self.qa0
        if self.latent in ['single','shared']:qg=qg+self.dg;qa=qa+self.da
        elif self.latent=='independent_half':
            # Each branch has 1024 geo and 1024 appearance freedoms; together
            # equal one full 2048+2048 latent, without claiming equal span.
            masks=F.one_hot(torch.arange(qg.shape[-1],device=qg.device)%2,2).T.to(qg.dtype)
            qg=qg.expand(2,-1)+self.dg.repeat_interleave(2,-1)*masks
            qa=qa.expand(2,-1)+self.da.repeat_interleave(2,-1)*masks
        raw=self.native.non_rgb_activation_head.deconv(qg).reshape(-1,64,10)
        app=self.native.post_rgb_delta_head(qa).reshape(-1,64,13)
        # Ordering identical to parent64 then cloned first32 across all arms.
        branch=(torch.arange(self.count,device=qg.device)>=self.count//2).long() if self.latent=='independent_half' else torch.zeros(self.count,device=qg.device,dtype=torch.long)
        delta=self.expansion@self.residual
        raw=raw[branch,self.slots]+delta[:,:10];app=app[branch,self.slots]+delta[:,10:]
        h=self.native.non_rgb_activation_head
        xyz=self.mu+self.radius[:,None]*raw[:,:3]+self.layout
        scale=torch.exp((raw[:,3:6]-h.scale_shift).clamp(max=math.log(h.scale_cap)))
        quat=F.normalize(raw[:,6:10],dim=-1);color,alpha=self.native._activate_post_output(app)
        if self.count==96:
            mask=(torch.arange(96,device=qg.device)<32)|(torch.arange(96,device=qg.device)>=64)
            alpha=torch.where(mask[:,None],split_alpha_from_logit(app[:,12:13]-2.),alpha)
        return torch.cat((xyz/4,alpha,scale/4,quat,color),-1)

ARMS={
 'K64':dict(count=64,latent='none'),
 'D0_single64':dict(count=64,latent='single',matched_residual=True),
 'D1_independent64':dict(count=64,latent='independent_half',matched_residual=True),
 'S_shared64':dict(count=64,latent='shared',matched_residual=True),
 'D2_single96':dict(count=96,latent='single',matched_residual=True),
 'D3_independent96':dict(count=96,latent='independent_half',matched_residual=True),
 'G96_full':dict(count=96,latent='none'),
 'G96_matched':dict(count=96,latent='none',matched_residual=True),
 'R64':dict(count=64,latent='none'),
}
