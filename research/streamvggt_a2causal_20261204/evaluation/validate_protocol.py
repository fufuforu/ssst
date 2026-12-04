"""Test real formal render_sample with deterministic model/camera fixture."""
import sys,json
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
import torch
torch.set_num_threads(2)
import numpy as np
import evaluate
from types import SimpleNamespace
from streamid.rendering import panoptic
class Memory:
    used={0}
    def __init__(self):self.cls=2
    def probabilities(self,word):
        p=torch.zeros(20);p[self.cls]=1;return p
class FakeModel:
    def __init__(self):
        self.c=SimpleNamespace(image_size=2,backbone_size=2,id_slots=4);self.memory=Memory();self.counts=[]
    def reset(self):self.t=0;self.gs=[];self.memory.cls=2
    def renderer(self,gs,channels,c2w,k):
        n=gs.shape[1];v=c2w.shape[1];self.counts.append(n)
        masks=torch.zeros(1,v,6,2,2);masks[:,:,0]=.8
        return dict(rgb=torch.full((1,v,3,2,2),n/10),masks=masks,alpha=torch.ones(1,v,1,2,2))
    def step(self,image):
        self.memory.cls=2+self.t;self.gs.append(torch.zeros(1,1,23))
        pose=torch.eye(4);pose[0,3]=self.t;k=torch.eye(3)
        scene=self.scene();out=self.renderer(scene['gaussians'],scene['channels'],pose[None,None],k[None,None])
        pred=panoptic(out['masks'][0],self.memory,4,alpha=out['alpha'][0])
        self.t+=1
        return dict(online_render=out,online_prediction=pred,geometry=dict(c2w=pose[None,None],intrinsics=k[None,None]))
    def scene(self):
        gs=torch.cat(self.gs,1);return dict(gaussians=gs,channels=torch.zeros(1,gs.shape[1],6))
model=FakeModel();poses=torch.eye(4)[None].repeat(6,1,1);poses[:,0,3]=torch.arange(6)/2
sample=dict(RGB=torch.rand(6,3,2,2),context_positions=[0,2],novel_positions=[1,3,4,5],GT_c2w=poses,GT_K=torch.eye(3),
    GT_sem=np.full((6,2,2),3),GT_ins=np.ones((6,2,2),dtype=np.int64))
evaluate.diagnose_frames=lambda *a:dict(context_frames=2)
out,d=evaluate.render_sample(model,sample,'cpu')
assert model.counts==[1,2,2],model.counts
assert torch.allclose(out['online']['rgb'][0],torch.full((3,2,2),.1))
assert torch.allclose(out['final_scene']['rgb'][0],torch.full((3,2,2),.2))
assert np.all(out['online']['semantic'][0]==3) and np.all(out['final_scene']['semantic'][0]==4)
assert np.array_equal(out['online']['semantic'][sample['novel_positions']],out['final_scene']['semantic'][sample['novel_positions']])
(R/'CPU_PROTOCOL_VALIDATION.json').write_text(json.dumps(dict(passed=True,actual_formal_render_function=True,scene_GS_counts=[1,2,2],online_frame0_class_votes_do_not_use_future=True,online_RGB_prefix=True,final_scene_all6=True,novel_identical=True,GPU_forward_verified=False),indent=2)+'\n')
print('PASS actual dual-mode evaluation: prefix RGB, snapshot class votes, final scene and identical Novel')
