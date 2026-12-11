"""Frozen official teacher plus initialized trainable camera/depth copies.

Scene construction receives only Context RGB. The independent auxiliary camera
traversal may also receive Novel RGB. The teacher stays eval/no_grad; student
heads and their caches are independent.
"""
import copy,math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.utils.checkpoint import checkpoint
from .backbone import FrozenStreamVGGT,camera_cached,depth_world_points
from .vendor.streamvggt.utils.pose_enc import pose_encoding_to_extri_intri


def checked_teacher(g):
    for name in ('depth','camera','c2w','intrinsics','points'):
        if not torch.isfinite(g[name]).all():raise FloatingPointError('Invalid official teacher '+name)
    fov=g['camera'][...,7:]
    if not ((fov>1e-3)&(fov<math.pi-1e-3)).all():raise FloatingPointError('Teacher FoV outside valid open interval')
    if not (g['depth']>0).all():raise FloatingPointError('Nonpositive teacher depth')


def constrain_pose(raw,teacher):
    # Per-frame bounds only: cannot depend on a future camera or clip baseline.
    t=teacher[...,:3];scale=.25*(t.norm(dim=-1,keepdim=True)+.1)
    translation=t+scale*torch.tanh((raw[...,:3]-t)/scale)
    tq=F.normalize(teacher[...,3:7],dim=-1);sq=F.normalize(raw[...,3:7],dim=-1)
    sq=torch.where((sq*tq).sum(-1,keepdim=True)<0,-sq,sq)
    rotation=F.normalize(tq+.25*torch.tanh((sq-tq)/.25),dim=-1)
    tf=teacher[...,7:];margin=torch.minimum(tf-1e-3,math.pi-1e-3-tf).clamp(max=.25)
    fov=tf+margin*torch.tanh((raw[...,7:]-tf)/margin)
    return torch.cat((translation,rotation,fov),-1)


def constrain_depth(raw_log,teacher):
    log_teacher=teacher.log();bound=math.log(4.)
    return (log_teacher+bound*torch.tanh((raw_log-log_teacher)/bound)).exp()


def camera_distillation(student_iterations,teacher_iterations):
    """AnySplat corresponding refinement outputs: gamma=.6, divided by 4.

    The iteration dimension is -2, not the frame dimension. Compare activated
    head outputs before the existing render-only safety constraints.
    """
    if student_iterations.shape!=teacher_iterations.shape or student_iterations.shape[-2:]!=(4,9):
        raise ValueError('Expected matching [...,4,9] camera refinement outputs')
    if not torch.isfinite(student_iterations).all() or not torch.isfinite(teacher_iterations).all():
        raise FloatingPointError('Nonfinite camera distillation output')
    teacher_iterations=teacher_iterations.detach()
    return sum(.6**(3-i)*F.huber_loss(student_iterations[...,i,:],teacher_iterations[...,i,:],delta=1.) for i in range(4))/4


def distillation_terms(g):
    td=g['teacher_depth']
    valid=torch.isfinite(td)&(td>0)
    depth=(g['depth'][valid]-td[valid]).square().mean()
    camera=camera_distillation(g['camera_iterations'],g['teacher_camera_iterations'])
    return depth,camera


class DistilledStreamVGGT(nn.Module):
    supports_camera_only = True
    def __init__(self,checkpoint,sha256,size=518):
        super().__init__();self.size=size;self.weight_sha256=sha256
        # Keep FP32 extractor mode identical in teacher, student and validation.
        self.teacher=FrozenStreamVGGT(checkpoint,sha256,size=size,use_amp=False).requires_grad_(False).eval()
        self.student_camera=copy.deepcopy(self.teacher.camera_head).requires_grad_(True)
        self.student_depth=copy.deepcopy(self.teacher.depth_head).requires_grad_(True)
        self.student_camera.fl_act='linear'
        self.student_depth.activation='linear'
        # Unused confidence output cannot supply a training target; teacher
        # confidence is retained for exactly the original SAM/FPS policy.
        self._install_checkpoints();self.reset()

    def _install_checkpoints(self):
        for block in self.student_camera.trunk:
            original=block.forward
            def wrapped(*args,_fn=original,**kwargs):
                def calculate(*inner_args,**inner_kwargs):
                    with sdpa_kernel(SDPBackend.MATH):return _fn(*inner_args,**inner_kwargs)
                if self.training and torch.is_grad_enabled():return checkpoint(calculate,*args,use_reentrant=False,**kwargs)
                return calculate(*args,**kwargs)
            block.forward=wrapped

    def train(self,mode=True):
        super().train(mode);self.teacher.eval();return self

    def reset(self):
        self.teacher.reset();self.student_camera_cache=[[None]*self.student_camera.trunk_depth for _ in range(4)]

    def cache_bytes(self):
        def size(x):
            if torch.is_tensor(x):return x.numel()*x.element_size()
            return sum(size(y) for y in x) if isinstance(x,(list,tuple)) else 0
        return self.teacher.cache_bytes()+size(self.student_camera_cache)

    def forward(self,images,streaming=False,camera_only=False):
        self.teacher.eval()
        with torch.no_grad():g=self.teacher(images,streaming=streaming)
        checked_teacher(g)
        layers=g.pop('native_layers');start=g.pop('patch_start_idx');b,t=images.shape[:2]
        with torch.autocast(images.device.type,enabled=False),sdpa_kernel(SDPBackend.MATH):
            if streaming:
                poses,self.student_camera_cache=camera_cached(self.student_camera,layers,self.student_camera_cache)
            else:poses=self.student_camera(layers)
            camera=constrain_pose(poses[-1],g['camera'].detach())
            extrinsics,k=pose_encoding_to_extri_intri(camera,(self.size,self.size))
            matrix=torch.eye(4,device=images.device).expand(b,t,4,4).clone();matrix[...,:3,:]=extrinsics
            c2w=torch.linalg.inv(matrix)
            # Same teacher features, camera head and causal cache; no unused
            # student depth graph in the auxiliary camera-only traversal.
            if camera_only:
                return dict(c2w=c2w,intrinsics=k)
            if self.training and torch.is_grad_enabled():
                def depth_forward(*values):
                    with torch.autocast(images.device.type,enabled=False):
                        return self.student_depth(list(values),images=g['rgb'],patch_start_idx=start)[0]
                raw_depth=checkpoint(depth_forward,*layers,use_reentrant=False)
            else:raw_depth=self.student_depth(layers,images=g['rgb'],patch_start_idx=start)[0]
            depth=constrain_depth(raw_depth,g['depth'].detach())
            points=depth_world_points(depth,k,c2w)
            iterations=torch.stack(poses,dim=2)
            teacher_iterations=g['camera_iterations'].detach()
            depth_loss,camera_loss=distillation_terms(dict(camera_iterations=iterations,teacher_camera_iterations=teacher_iterations,depth=depth,teacher_depth=g['depth']))
        out=dict(g,teacher_depth=g['depth'].detach(),teacher_camera=g['camera'].detach(),teacher_camera_iterations=teacher_iterations,teacher_intrinsics=g['intrinsics'].detach(),teacher_c2w=g['c2w'].detach(),camera=camera,camera_iterations=iterations,depth=depth,c2w=c2w,intrinsics=k,points=points,distill_depth=depth_loss,distill_camera=camera_loss)
        for name in ('depth','camera','intrinsics','points'):
            if not torch.isfinite(out[name]).all():raise FloatingPointError('Invalid student '+name)
        return out
