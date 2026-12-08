"""A2 superpoint allocation/pooling, applied independently to each causal frame."""
import hashlib,io,json,random
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .anchors import unproject
from .a2_superpoints import UnifiedQueryConfig,lift_context_cloud,SuperpointQueryInitializer,scatter_mean
from .a2_allocation import allocate

A2=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/A2')
CACHE=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/qp_anchor_pair_20261026_v1/v1/frozen_cache/esam')
SAM=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/ssst_dual_stream_assets/sam_vit_b_01ec64.pth')
SAM_SHA='ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912'

class Proposals:
    """Read-only SHA-pinned cache; identical frozen ESAM generator on misses."""
    def __init__(self):
        p=A2/'SAM_CACHE_SHA256.json';blob=p.read_bytes()
        assert hashlib.sha256(blob).hexdigest()=='e2d97b7c6bf45c3488114129f68f109a69db2b5f1926968fbaa7ce7f487810de'
        self.pins=json.loads(blob)['entries'];self.lru=OrderedDict();self.generator=None
        self.stats=dict(hits=0,online=0,invalid_cache=0)

    @torch.no_grad()
    def __call__(self,rgb):
        assert rgb.shape==(1,1,3,256,256)
        view=rgb[0,0].detach().float().cpu().contiguous()
        key=hashlib.sha256(str(tuple(view.shape)).encode()+view.numpy().tobytes()).hexdigest()
        if key in self.lru:
            self.lru.move_to_end(key);return [self.lru[key]]
        masks=None;path=CACHE/key[:2]/(key+'.pt')
        if key in self.pins and path.is_file():
            blob=path.read_bytes()
            if hashlib.sha256(blob).hexdigest()!=self.pins[key]:raise ValueError('Pinned SAM cache changed: '+str(path))
            try:
                rows=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True);masks=[]
                for row in rows:
                    assert row['height']==row['width']==256
                    bits=row['bits'];assert bits.dtype==torch.uint8 and bits.numel()==8192
                    mask=np.unpackbits(bits.numpy(),count=65536).reshape(256,256).astype(bool)
                    assert int(mask.sum())==row['area']
                    masks.append(dict(mask=mask,area=int(row['area'])))
                self.stats['hits']+=1
            except (EOFError,RuntimeError,ValueError,AssertionError,KeyError,TypeError):
                self.stats['invalid_cache']+=1;masks=None
        if masks is None:
            py=random.getstate();np_rng=np.random.get_state();cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state(rgb.device) if rgb.is_cuda else None
            try:
                if self.generator is None:
                    from segment_anything import sam_model_registry,SamAutomaticMaskGenerator
                    assert hashlib.sha256(SAM.read_bytes()).hexdigest()==SAM_SHA
                    model=sam_model_registry['vit_b'](checkpoint=str(SAM)).to(rgb.device).eval().requires_grad_(False)
                    self.generator=SamAutomaticMaskGenerator(model,points_per_side=32,points_per_batch=64,pred_iou_thresh=.88,stability_score_thresh=.95,stability_score_offset=1.,box_nms_thresh=.7,crop_n_layers=0,crop_nms_thresh=.7,crop_overlap_ratio=512/1500,crop_n_points_downscale_factor=1,min_mask_region_area=0,output_mode='binary_mask')
                image=(view.clamp(0,1)*255).round().byte().permute(1,2,0).numpy()
                masks=[dict(mask=m['segmentation'],area=m['area']) for m in self.generator.generate(np.ascontiguousarray(image))]
                self.stats['online']+=1
            finally:
                random.setstate(py);np.random.set_state(np_rng);torch.set_rng_state(cpu)
                if cuda is not None:torch.cuda.set_rng_state(cuda,rgb.device)
        self.lru[key]=masks
        if len(self.lru)>16:self.lru.popitem(last=False)
        return [masks]

class SpatialInitializer(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;self.config=UnifiedQueryConfig(dim=256,max_superpoints=512)
        self.input=nn.Sequential(nn.LayerNorm(c.reconstruction_dim),nn.Linear(c.reconstruction_dim,256))
        self.pool=SuperpointQueryInitializer(self.config)
        self.projection=nn.Linear(256,c.reconstruction_dim)
        self.proposals=Proposals();self.last=[];self.last_clouds=[]

    def forward(self,geometry,context):
        b,t=geometry['depth'].shape[:2];assert b==1
        rgb=geometry['input_rgb'];gh,gw=geometry['grid'];outputs=[];self.last=[];self.last_clouds=[]
        for j in range(t):
            image=rgb[:,j:j+1]
            with torch.autocast(rgb.device.type,enabled=False):
                depth=F.interpolate(geometry['depth'][:,j].permute(0,3,1,2).float(),size=(256,256),mode='bilinear',align_corners=False)[:,None]
                conf=F.interpolate(geometry['confidence'][:,j,None].float(),size=(256,256),mode='bilinear',align_corners=False)[:,None]
                k=geometry['intrinsics'][:,j:j+1].float().clone();k[...,:2,:]*=256/self.c.backbone_size
                point=unproject(depth,k,geometry['c2w'][:,j:j+1].float())
                omega=dict(points=point,depth=depth,confidence=conf)
                with torch.no_grad():proposals=self.proposals(image)
            feature=context[j:j+1].transpose(1,2).reshape(1,1,-1,gh,gw)
            cloud=lift_context_cloud(omega,feature,image,self.config,proposals=proposals)
            self.last_clouds.append({name:value.detach() if torch.is_tensor(value) else value for name,value in cloud.items() if name!='features'})
            plan=allocate(cloud['points'],cloud['point_superpoint_ids'],budget=self.c.tokens_per_frame)
            cloud=dict(cloud,features=self.input(cloud['features']))
            pooled=self.pool(cloud)
            ix=plan['indices']
            live_points=scatter_mean(point[0].reshape(-1,3)[cloud['source_indices']],cloud['source_to_point'],len(cloud['points']))
            mu=live_points[ix];ell=cloud['scale'].clamp_min(.05)
            d=torch.cdist(mu.detach().float(),mu.detach().float());d.fill_diagonal_(torch.inf)
            radius=d.topk(6,largest=False).values[:,-1].clamp(min=.01*ell,max=.3*ell)
            first=torch.full((len(cloud['points']),),len(cloud['source_indices']),device=rgb.device,dtype=torch.long)
            first.scatter_reduce_(0,cloud['source_to_point'],torch.arange(len(cloud['source_indices']),device=rgb.device),reduce='amin')
            source=cloud['source_indices'][first[ix]]
            color=image.permute(0,1,3,4,2).reshape(-1,3)[source]
            xy=torch.stack(((source%256+.5)*2/256-1,(source//256+.5)*2/256-1),-1)
            visual=F.grid_sample(feature[:,0],xy[None,:,None],padding_mode='border',align_corners=False)[:,:,:,0].transpose(1,2)[0]
            structure=self.projection(pooled['query'][0,plan['owner']])
            outputs.append((mu,radius,color,visual,source,structure))
            self.last.append(dict(plan['diagnostics'],**self.proposals.stats))
        return tuple(torch.stack([x[k] for x in outputs]) for k in range(6))
