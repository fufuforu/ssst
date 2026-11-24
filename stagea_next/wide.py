"""1024-wide object queries read detached native anchors, not image tokens.

Cloud geometry/partitions and the reconstruction SP initializer stay unchanged.
Learned understanding point features, memory, controller and masks all widen.
"""
from dataclasses import replace
import math
import torch
from torch import nn
from torch.nn import functional as F

def geometry_bias(mu,c,s):
    thing=-.5*((mu[:,None]-c[:,:,None])/s[:,:,None]).square().sum(-1)
    return torch.cat((thing,thing.new_zeros((mu.shape[0],2,mu.shape[1]))),1)

def update_geometry(layer,R,mu,q,c,s,ell):
    weights=R[:,:c.shape[1]];ce=torch.einsum('bqt,btd->bqd',weights,mu)
    var=torch.einsum('bqt,btqd->bqd',weights,(mu[:,:,None]-ce[:,None]).square())
    low=.05*ell[:,None,None];high=2*ell[:,None,None];se=(var+low.square()).sqrt().clamp(min=low,max=high)
    delta=.25*(ce-c)+.05*ell[:,None,None]*layer.W_c(layer.ln_geom(q)).tanh()
    delta=delta*(.25*ell[:,None,None]/(delta.norm(dim=-1,keepdim=True)+1e-6)).clamp(max=1)
    v=torch.log(s/ell[:,None,None])+.25*torch.log(se/s).clamp(-math.log(2),math.log(2))+.1*layer.W_s(layer.ln_geom(q)).tanh()
    return c+delta,ell[:,None,None]*v.clamp(math.log(.05),math.log(2)).exp()

class AnchorAttention(nn.Module):
    def __init__(self,d=1024):
        super().__init__();self.d=d;self.heads=8
        self.Q=nn.Linear(d,d);self.K=nn.Linear(d,d);self.V=nn.Linear(d,d);self.O=nn.Linear(d,d)
    def forward(self,q,a,bias):
        b,n,_=q.shape;k=a.shape[1];h=self.heads;r=self.d//h
        qh=self.Q(q).reshape(b,n,h,r).transpose(1,2);kh=self.K(a).reshape(b,k,h,r).transpose(1,2);vh=self.V(a).reshape(b,k,h,r).transpose(1,2)
        logits=qh@kh.transpose(-1,-2)/math.sqrt(r)+bias[:,None]
        if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite wide anchor attention')
        weights=logits.softmax(-1)
        return self.O((weights@vh).transpose(1,2).reshape(b,n,self.d)),weights

class AnchorObjectLayer(nn.Module):
    def __init__(self,d=1024):
        super().__init__();self.d=d;self.anchor_attention=AnchorAttention(d)
        self.norms=nn.ModuleList([nn.LayerNorm(d,eps=1e-5) for _ in range(4)])
        self.self_attn=nn.MultiheadAttention(d,8,dropout=0,batch_first=True)
        self.ffn=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.ln_geom=nn.LayerNorm(d,eps=1e-5);self.W_c=nn.Linear(d,3);self.W_s=nn.Linear(d,3)
    def forward(self,h,a,mu,q,c,s,ell,image,mask_embedder,f_anchor,exposure):
        ev,R=self.anchor_attention(q,a,geometry_bias(mu,c,s));q1=self.norms[0](q+ev)
        # Preserve four normalization stages; image evidence is deliberately absent.
        q2=self.norms[1](q1);q3=self.norms[2](q2+self.self_attn(q2,q2,q2,need_weights=False)[0]);qnew=self.norms[3](q3+self.ffn(q3))
        cnew,snew=update_geometry(self,R.mean(1),mu,qnew[:,:c.shape[1]],c,s,ell)
        mq=mask_embedder(qnew);logits=F.normalize(f_anchor,dim=-1,eps=1e-6)@F.normalize(mq,dim=-1,eps=1e-6).transpose(1,2)/.1
        route=torch.cat((logits+geometry_bias(mu,cnew,snew).transpose(1,2),logits.new_zeros((*logits.shape[:2],1))),-1).softmax(-1)
        return dict(q=qnew,c=cnew,s=snew,route=route,joint_delta=torch.zeros_like(h),joint_h_norm=h.norm(dim=-1),evidence_attention=R,anchor_embedding=a,f_anchor=f_anchor,m_query=mq,anchor_mask_logits=f_anchor@mq.transpose(1,2),anchor_membership=(f_anchor@mq.transpose(1,2)).sigmoid(),ell=ell)

class WideMemory(nn.Module):
    def __init__(self,d=1024):
        super().__init__();self.d=d
        self.projections=nn.ModuleList([nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,d)) for _ in range(4)])
        self.layer_logits=nn.Parameter(torch.zeros(4));self.local=nn.Sequential(nn.Conv2d(3,64,3,padding=1),nn.GELU(),nn.Conv2d(64,d,3,padding=1))
        self.refine=nn.Sequential(nn.Conv2d(d,d,3,padding=1),nn.GELU(),nn.Conv2d(d,d,1));self.mask_embedder=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
    def forward(self,layers,rgb):
        b,v=rgb.shape[:2];patches=sum(w*proj(x.float()) for w,proj,x in zip(self.layer_logits.softmax(0),self.projections,layers))
        grid=patches.reshape(b*v,32,32,self.d).permute(0,3,1,2);grid=F.interpolate(grid,size=(128,128),mode='bilinear',align_corners=False)
        local=self.local(F.interpolate(rgb.flatten(0,1),size=(128,128),mode='bilinear',align_corners=False))
        return self.refine(grid+local).reshape(b,v,self.d,128,128)

class WideInitializer(nn.Module):
    def __init__(self,config):
        super().__init__()
        from tokengs.models.unified_superpoints import SuperpointQueryInitializer
        self.pool=SuperpointQueryInitializer(replace(config,dim=1024))
    def forward(self,cloud):
        assert cloud['features'].shape[-1]==1024
        return self.pool(cloud)

class WideController(nn.Module):
    def __init__(self):
        super().__init__();d=1024
        self.ln_h=nn.LayerNorm(1024,eps=1e-5);self.proj_h=nn.Linear(1024,d);self.proj_m=nn.Linear(4,d);self.ln_x=nn.LayerNorm(d,eps=1e-5)
        self.stuff_seed=nn.Parameter(torch.empty(2,d));self.stuff_ln=nn.LayerNorm(d,eps=1e-5)
        self.W_mask_a=nn.Linear(d,d);self.ln_mask_a=nn.LayerNorm(d,eps=1e-5)
        self.layers=nn.ModuleDict({f'L{i}':AnchorObjectLayer(d) for i in (6,8,10,12)})
        self.child_index_embedding=nn.Embedding(64,16);self.child_mlp=nn.Sequential(nn.Linear(d+30,d),nn.GELU(),nn.Linear(d,d));self.W_res=nn.Linear(d,d)
        self.class_ln=nn.LayerNorm(d,eps=1e-5);self.class_head=nn.Linear(d,19)
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:nn.init.zeros_(m.bias)
        nn.init.normal_(self.stuff_seed,std=.02);nn.init.normal_(self.child_index_embedding.weight,std=.02)
        for layer in self.layers.values():
            nn.init.xavier_uniform_(layer.self_attn.in_proj_weight);nn.init.zeros_(layer.self_attn.in_proj_bias)
            for m in [layer.anchor_attention.O,layer.self_attn.out_proj,layer.ffn[-1],layer.W_c,layer.W_s]:
                nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
        for m in [self.child_mlp[-1],self.W_res]:nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
    def encode_token(self,h,mu,radii,ell):
        geom=torch.cat((mu/ell.reshape(-1,1,1),torch.log((radii/ell[:,None]).clamp(1e-4,1e4)).unsqueeze(-1)),-1)
        return self.ln_x(self.proj_h(self.ln_h(h))+self.proj_m(geom))
    def classify(self,q):
        logits=self.class_head(self.class_ln(q[:,:-2]));return dict(thing_logits19=logits,p_class=logits.softmax(-1))
    def gaussian_child_features(self,a,f_anchor,g,mu,radii):
        if g.shape[-1]==23:g=torch.cat((g[...,:11],g[...,11:14]*.28209479177387814+.5),-1)
        b,n=a.shape[:2];children,remainder=divmod(g.shape[1],n)
        if remainder or not 1<=children<=64:raise ValueError('Invalid child budget')
        child=g.reshape(b,n,children,14);radius=radii[:,:,None,None]
        delta=((child[...,:3]-mu[:,:,None])/(radius+1e-6)).clamp(-5,5);scale=(child[...,4:7].clamp_min(1e-8)/(radius+1e-6)).log().clamp(-5,5)
        geom=torch.cat((delta,scale,child[...,7:11],child[...,3:4],child[...,11:14]),-1)
        emb=self.child_index_embedding.weight[:children][None,None].expand(b,n,-1,-1)
        residual=self.child_mlp(torch.cat((a[:,:,None].expand(-1,-1,children,-1),geom,emb),-1))
        return (f_anchor[:,:,None]+residual).reshape(b,n*children,1024),residual

def install_wide(model):
    from tokengs.models.qp_anchor_joint4 import AnchorBaselineCore
    class WideCore(AnchorBaselineCore):
        def forward(self,cloud,memory,superpoint_ids=None):
            from tokengs.models.qp_anchor_joint4 import READ_LAYERS,model_input,scale_gaussians,superpoint_scene_normalization,lift_features
            if superpoint_ids is not None:cloud=dict(cloud,point_superpoint_ids=superpoint_ids)
            under=self.initializer.understanding(cloud);fm=memory['fm'];row=memory['native'];self.read_states={};self.capture=True
            self.reconstruction.vggt_encoder.row=row;self.reconstruction.anchor_seed=memory['anchor_seed']
            try:
                with torch.autocast(row['rgb'].device.type,dtype=torch.bfloat16,enabled=self.training and row['rgb'].is_cuda):g_native=self.reconstruction.forward_gaussians(model_input(row)).float()
            finally:self.capture=False;self.reconstruction.vggt_encoder.row=None
            reads=self.read_states;self.read_states={};assert set(reads)==set(READ_LAYERS)
            g=scale_gaussians(g_native,.25);q=c=s=ell=None;states=[]
            for layer in READ_LAYERS:
                raw=reads[layer];anchor_mu,anchor_radius=self.reconstruction.anchor_reads[layer]
                with torch.no_grad(),torch.autocast(raw.device.type,dtype=torch.bfloat16,enabled=self.training and raw.is_cuda):
                    partial=self.reconstruction._decode_partial_gaussians_at(raw,anchor_mu,anchor_radius).float();k=self.reconstruction.opt.num_gaussians_per_token
                    mu=partial[...,:3].reshape(1,-1,k,3).mean(2)*.25;radii=partial[...,3:6].reshape(1,-1,k,3).mean((2,3)).clamp_min(1e-4)*.25
                h=self.native_to_baseline(raw)
                if layer==6:
                    origin,ell=superpoint_scene_normalization(mu);stuff=self.panoptic.stuff_ln(fm.mean((1,3,4))[:,None]+self.panoptic.stuff_seed[None]);q=torch.cat((under['query'],stuff),1);c=under['centers'];s=under['radii'][...,None].expand(-1,-1,3)
                a=self.panoptic.encode_token(h,mu,radii,ell);f=self.panoptic.ln_mask_a(self.panoptic.W_mask_a(a))
                semantic=self.panoptic.layers[f'L{layer}'](h,a,mu,q,c,s,ell,None,self.semantic_memory.mask_embedder,f,0)
                q,c,s=semantic['q'],semantic['c'],semantic['s'];states.append(dict(semantic,layer=layer,tokens=h,mu=mu,radii=radii,scene_origin=origin))
            final=states[-1];n=under['query'].shape[1];sg=g.detach()
            grid=F.interpolate(fm.flatten(0,1),size=(256,256),mode='bilinear',align_corners=False).reshape(1,2,1024,256,256)
            evidence,gate,_=lift_features(grid,sg,memory['decoder'],memory['renderer']);child,_=self.panoptic.gaussian_child_features(final['anchor_embedding'],final['f_anchor'],sg,final['mu'],final['radii'])
            features=gate*evidence+(1-gate)*child+.1*self.panoptic.W_res(child).tanh();logits=features@self.semantic_memory.mask_embedder(q).transpose(1,2)
            classification=self.panoptic.classify(q);final.update(classification);count=self.reconstruction.opt.num_gs_tokens;parent=torch.arange(count,device=g.device).repeat_interleave(self.reconstruction.opt.num_gaussians_per_token)
            return dict(states=states,gaussians=g,native_gaussians=g_native,gaussian_membership=logits.sigmoid(),gaussian_mask_logits=logits,thing_logits19=classification['thing_logits19'],p_class=classification['p_class'],q_pre=under['query'],unified_query=q[:,:n],superpoints=under,cloud=cloud,pred_iou=None,gaussian_parent_anchor=parent,gaussian_parent_query=parent,gaussian_parent_query_semantics='legacy_alias_of_anchor_index_not_object_query',num_thing_queries=n,num_superpoint_queries=n,num_object_queries=n,num_stuff_queries=2,num_reconstruction_anchors=count,num_gaussians=g.shape[1],initial_anchor_mu=memory['anchor_seed']['mu']*.25,initial_anchor_radius=memory['anchor_seed']['radius']*.25,anchor_point_indices=memory['anchor_seed']['indices'][0])
    native=model.core.reconstruction;identity={n:(p.data_ptr(),p._version) for n,p in native.named_parameters()}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261124);model.gfm_projection=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,1024));model.core.initializer.understanding=WideInitializer(model.config);model.core.semantic_memory=WideMemory();model.core.panoptic=WideController()
    model.core.__class__=WideCore
    model.config=replace(model.config,dim=1024);model.core.config=model.config
    assert identity=={n:(p.data_ptr(),p._version) for n,p in native.named_parameters()},'Understanding replacement changed reconstruction'
    return model
