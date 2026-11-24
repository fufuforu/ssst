"""Independent B1 token/child budget experiment; retain native free offsets."""
from pathlib import Path
import ast


def budget(cfg):
    tokens=cfg['token_count'];children=cfg['children_per_token']
    if type(tokens) is not int or type(children) is not int or tokens<7 or not 1<=children<=64:
        raise ValueError('Positive integer budget, >=7 tokens, 1..64 children required')
    if cfg['num_gaussians']!=tokens*children:raise ValueError('Inconsistent Gaussian budget')
    return tokens,children


def native_options(cfg):
    from native_scannet.core import options
    tokens,children=budget(cfg)
    return options().evolve(num_gs_tokens=tokens,num_gaussians_per_token=children)


def install(model,cfg):
    from sprecon.model import install as install_sp
    from sprecon.numeric_head import install as install_safe_head
    tokens,children=budget(cfg);native=model.core.reconstruction
    assert native.opt.num_gs_tokens==tokens and native.opt.num_gaussians_per_token==children
    assert native.gs_tokens.shape[0]==tokens and native.post_rgb_gs_tokens.shape[0]==tokens
    assert native.non_rgb_activation_head.deconv.out_features==10*children
    assert native.post_rgb_delta_head.out_features==13*children
    install_sp(model,'B1');install_safe_head(native)
    assert native.sp_initializer.budget==tokens and not hasattr(native,'sp_centers')
    return model


def patch_baseline(code):
    """Edit only a NEW sealed dependency copy; preserve ZERO semantic weight shapes."""
    code=Path(code);edits=[]
    path=code/'tokengs/models/qp_anchor_joint4.py';text=path.read_text()
    for old,new in [
        ('reshape(1,-1,64,3)','reshape(1,-1,self.reconstruction.opt.num_gaussians_per_token,3)'),
        ('repeat_interleave(64)','repeat_interleave(self.reconstruction.opt.num_gaussians_per_token)')]:
        assert old in text,old;text=text.replace(old,new)
    ast.parse(text);path.write_text(text);edits.append(str(path.relative_to(code)))
    path=code/'tokengs/models/dynamic_panoptic_controller.py';text=path.read_text()
    old="        if gaussians.shape!=(batch,anchors*64,14):raise ValueError('64 children per reconstruction superpoint required')"
    new="""        children,remainder=divmod(gaussians.shape[1],anchors)
        if remainder or not 1<=children<=self.child_index_embedding.num_embeddings or gaussians.shape!=(batch,anchors*children,14):raise ValueError('Invalid uniform Child grouping')"""
    assert old in text;text=text.replace(old,new)
    for old,new in [('reshape(batch,anchors,64,14)','reshape(batch,anchors,children,14)'),
                    ('self.child_index_embedding.weight[None,None]','self.child_index_embedding.weight[:children][None,None]'),
                    ('expand(-1,-1,64,-1)','expand(-1,-1,children,-1)'),('reshape(batch,anchors*64,256)','reshape(batch,anchors*children,256)')]:
        assert old in text,old;text=text.replace(old,new)
    ast.parse(text);path.write_text(text);edits.append(str(path.relative_to(code)))
    return edits


def trainer(text):
    """Adapt the ORIGINAL fresh B1 loop; do not replay or load a trained B1."""
    old='from sprecon.model import install';assert text.count(old)==1
    text=text.replace(old,'from sprecon.budget_variant import install, native_options')
    old='scene_scale_head=False,adaptation_config=cfg).to(device)';assert text.count(old)==1
    text=text.replace(old,'scene_scale_head=False,adaptation_config=cfg,native_options=native_options(cfg)).to(device)')
    old="install(model,cfg['arm'])";assert text.count(old)==1;text=text.replace(old,'install(model,cfg)')
    old='from scripts.resilient_esam_cache import install_caches as install_readonly_caches';assert old in text
    text=text.replace(old,'from sprecon.sam_cache_parity import install_caches as install_readonly_caches')
    old='        if not a.smoke and (step+1)%1043==0:';assert text.count(old)==1
    text=text.replace(old,'        if not a.smoke and ((step+1)==100 or (step+1)%250==0 or (step+1)%1043==0):')
    old='            adam.consolidate_state_dict(to=0)';assert text.count(old)==1
    text=text.replace(old,'            rng_by_rank=[None]*world\n            dist.all_gather_object(rng_by_rank,dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state()))\n'+old)
    text=text.replace('update_in_epoch=0,full_updates=step+1),meta=meta)','update_in_epoch=(step+1)%1043,full_updates=step+1),meta=meta,rng_by_rank=rng_by_rank)')
    ast.parse(text);return text


def exporter(text):
    old='scene_scale_head=False,adaptation_config=cfg).to(device)';assert text.count(old)==1
    text=text.replace(old,'scene_scale_head=False,adaptation_config=cfg,native_options=native_options(cfg)).to(device)')
    text=text.replace('from sprecon.model import install as install_sp','from sprecon.budget_variant import install as install_sp, native_options')
    assert "install_sp(model,os.environ['SP_ARM'])" in text
    text=text.replace("install_sp(model,os.environ['SP_ARM'])",'install_sp(model,cfg)')
    return repair_exporter_import_order(text)


def repair_exporter_import_order(text):
    """Bind constructor options before use, including previously sealed exports.

    The SIU adapter installs its budget helper inside main. Importing that
    helper after constructing the model makes native_options an unbound local.
    Keep the import local but move it before construction; don't change weights,
    native options, the installer, or any rendering/evaluation code.
    """
    binding='    from sprecon.budget_variant import install as install_sp, native_options\n'
    constructor='    model=AnchorQPUnposedGT('
    assert text.count(binding)==1 and text.count(constructor)==1
    text=text.replace(binding,'')
    text=text.replace(constructor,binding+constructor)
    ast.parse(text)
    return text
