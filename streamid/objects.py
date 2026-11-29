import math
import torch
from torch import nn
from torch.nn import functional as F


class ObjectLayer(nn.Module):
    def __init__(self,c):
        super().__init__()
        d=c.object_dim
        self.cross=nn.MultiheadAttention(d,c.object_heads,batch_first=True)
        self.self_attention=nn.MultiheadAttention(d,c.object_heads,batch_first=True) if c.object_self_attention else None
        self.norms=nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.ffn=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))

    def forward(self,q,memory):
        q=self.norms[0](q+self.cross(q,memory,memory,need_weights=False)[0])
        if self.self_attention is not None:
            q=self.norms[1](q+self.self_attention(q,q,q,need_weights=False)[0])
        return self.norms[2](q+self.ffn(q))


class Objects(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c
        self.input=nn.Sequential(nn.LayerNorm(c.reconstruction_dim),nn.Linear(c.reconstruction_dim,c.object_dim))
        self.queries=nn.Parameter(torch.randn(c.object_queries,c.object_dim)*.02)
        self.layers=nn.ModuleList([ObjectLayer(c) for _ in range(c.object_layers)])
        self.classifier=nn.Linear(c.object_dim,21)  # ScanNet20 + no-object
        self.anchor_projection=nn.Linear(c.object_dim,c.object_dim)
        self.object_projection=nn.Linear(c.object_dim,c.object_dim)
        self.logit_scale=nn.Parameter(torch.tensor(math.log(1/.07)))

    def forward(self,tokens):
        b,t,n,_=tokens.shape; c=self.c
        memory=self.input(tokens.flatten(0,1))
        q=self.queries[None].expand(b*t,-1,-1)
        for layer in self.layers: q=layer(q,memory)
        logits=torch.einsum('bnd,bqd->bnq', F.normalize(self.anchor_projection(memory),dim=-1),
            F.normalize(self.object_projection(q),dim=-1))*self.logit_scale.exp().clamp(max=100)
        # InsTok3D's actual code includes a zero-logit VOID, beyond the paper softmax.
        raw=torch.cat((logits,logits.new_zeros(b*t,n,1)),-1).softmax(-1)
        classes=self.classifier(q)
        # Suppressed no-object mass returns to VOID; remaining queries are never renormalized.
        mass=raw[...,:-1]*(1-classes.softmax(-1)[...,-1])[:,None]
        membership=torch.cat((mass,1-mass.sum(-1,keepdim=True)),-1)
        return dict(object_tokens=q.reshape(b,t,c.object_queries,-1),
            class_logits=classes.reshape(b,t,c.object_queries,21),
            mask_logits=logits.reshape(b,t,n,c.object_queries),
            token_membership=membership.reshape(b,t,n,c.object_queries+1),
            gaussian_membership=membership.repeat_interleave(c.children,dim=1).reshape(b,t,n*c.children,c.object_queries+1))
