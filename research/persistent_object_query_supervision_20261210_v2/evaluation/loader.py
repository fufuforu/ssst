import json
from pathlib import Path
import torch
from streamid.config import Config
from streamid.distilled_backbone import DistilledStreamVGGT
from streamid.model import Model
from streamid.rendering import Renderer
from streamid.runtime import prepare_renderer
ROOT=Path(__file__).resolve().parent
def load_model(device):
    settings=json.loads((ROOT/'CONFIG.json').read_text());training=Path(settings['training_root'])
    complete=json.loads((training/'run/COMPLETE.json').read_text())
    assert complete['status']=='COMPLETED' and complete['updates']==4172 and complete['world']==8
    native_validation=json.loads((training/'run/VALIDATION.json').read_text());assert native_validation['clips']==1625
    receipt=json.loads((training/'run/CHECKPOINT.json').read_text())
    assert receipt['step']==4172 and receipt['epoch']==4 and receipt['offset']==0 and receipt['world']==8
    path=Path(receipt['directory'])/'model.pt';st=path.stat()
    state=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    assert state['step']==4172 and state['epoch']==4 and state['offset']==0 and state['world']==8 and state['budget']==4172
    pin=json.loads((ROOT/'OFFICIAL_WEIGHTS.json').read_text());assert state['official_sha256']==pin['sha256']
    c=Config(**state['config']);assert c.training_camera_protocol==c.evaluation_camera_protocol=='anysplat_style_existing_causal_student';assert c.context_frontend=='sequential_full_BPTT';assert c.object_queries==0 and c.render_depth_weight==.1 and not c.render_depth_detach and not c.render_depth_normalize_by_mean and not c.render_depth_use_alpha_mask
    assert c.evaluation_camera_protocol=='anysplat_style_existing_causal_student'
    assert c.context_views==2 and c.geometry_source=='depth_unprojected' and c.isolate_understanding
    assert c.ome_mode=='update' and c.ome_gaussian_aware, 'Require complete GS-aware update'
    backbone=DistilledStreamVGGT(pin['path'],pin['sha256'],size=c.backbone_size)
    assert c.id_new_threshold==0.18864953517913818
    model=Model(c,backbone)
    assert model.identity.is_explicit and c.ome_gaussian_aware and c.ome_mode=='update'
    expected={k for k in model.state_dict() if not k.startswith('backbone.teacher.')}
    assert set(state['model'])==expected,'Final checkpoint key schema differs from sealed evaluation source'
    missing=model.load_state_dict(state['model'],strict=False)
    teacher={k for k in model.state_dict() if k.startswith('backbone.teacher.')}
    assert not missing.unexpected_keys and set(missing.missing_keys)==teacher
    report=dict(passed=True,task_and_student_strict=True,teacher_pinned=True,task_key_count=len(expected),
        task_step=state['step'],task_epochs=state['epoch'],source_checkpoint=str(path),source_size=st.st_size,
        source_mtime_ns=st.st_mtime_ns,training_job=settings['training_job'],variant=settings['variant'],
        official_teacher_sha256=pin['sha256'],config=state['config'],new_training_updates=0)
    report.update(fixed_NEW_threshold=c.id_new_threshold,threshold_fixed_before_training=True,post_training_calibration=False)
    del state
    model=model.to(device).eval().requires_grad_(False)
    if str(device)!='cpu':prepare_renderer();model.renderer=Renderer(c.image_size)
    return model,report


