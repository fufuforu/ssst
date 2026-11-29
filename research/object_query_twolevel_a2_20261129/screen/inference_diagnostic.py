"""Read-only numeric/state diagnosis. Never performs an optimizer update.

Production model, original parity tolerances and joint preflight are unchanged.
"""
import gc,json,os,time,traceback
from contextlib import contextmanager
import torch
from .native import ROOT,load_a2,LiveReconstruction,SceneDecoder,scale_gs
from .train import load_blob,device_tree,write


KEYS=('gaussians','membership','object_ids','active_mask','p_class')


def difference(a,b):
    a=a.detach().cpu();b=b.detach().cpu()
    if a.shape!=b.shape:return dict(shape_equal=False,a=list(a.shape),b=list(b.shape),strict_close=False)
    exact=torch.equal(a,b)
    if not a.is_floating_point():return dict(shape_equal=True,exact=exact,strict_close=exact,elements=a.numel())
    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    delta=(a.double()-b.double()).abs()
    close=delta<=(1e-5+1e-4*b.double().abs())
    return dict(shape_equal=True,finite=finite,exact=exact,strict_close=bool(close.all()),elements=a.numel(),
        max_abs=float(delta.max()),mean_abs=float(delta.mean()),fraction_outside_original_tolerance=float((~close).double().mean()))


def tensor_fields(value):
    return {k:v.detach().cpu().clone() for k,v in value.items() if torch.is_tensor(v)}


def comparisons(a,b):return {k:difference(a[k],b[k]) for k in a.keys()&b.keys()}


def compare_runs(a,b):
    records=[]
    for left,right in zip(a,b):
        values=comparisons(left,right)
        for name,sl in [('xyz',slice(0,3)),('opacity',slice(3,4)),('scale',slice(4,7)),
            ('rotation',slice(7,11)),('SH_DC',slice(11,14)),('SH_rest',slice(14,None))]:
            values['gs_'+name]=difference(left['gaussians'][...,sl],right['gaussians'][...,sl])
        records.append(values)
    return records


@torch.no_grad()
def capture(model,frames,mode,bf16):
    # Equal RNGs are diagnostic controls, not a claim that all CUDA reductions
    # are deterministic. Record actual RNG consumption too.
    torch.manual_seed(191);torch.cuda.manual_seed_all(191)
    cpu_rng=torch.get_rng_state().clone();gpu_rng=torch.cuda.get_rng_state().clone()
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):
        if mode=='sequence':outputs,state=model(frames)
        else:
            state=None;outputs=[]
            for frame in frames:
                out,state=model.step(frame,state);outputs.append(out)
    result=[{k:out['full'][k].detach().cpu().clone() for k in KEYS} for out in outputs]
    metadata=dict(mode=mode,compute='BF16' if bf16 else 'FP32',state_step=state['step'],
        tokens=int(state['spatial'].latent_tokens.shape[1]),unique_token_ids=int(state['spatial'].token_ids.unique().numel()),
        no_persistent_GS='gs_parts' not in state and 'decoded_parts' not in state,
        cpu_rng_unchanged=bool(torch.equal(cpu_rng,torch.get_rng_state())),
        gpu_rng_unchanged=bool(torch.equal(gpu_rng,torch.cuda.get_rng_state())))
    del outputs,state
    return result,metadata


@contextmanager
def replay_native_seed(model,frames):
    """Diagnostic input isolation only; restored before leaving this context."""
    initializer=model.reconstruction.decoder.native.sp_initializer
    original=initializer.forward
    seeds={id(f['native_observation']['cloud']):f['native_observation']['seed'] for f in frames}
    def replay(cloud,seed):return seeds[id(cloud)]
    initializer.forward=replay
    try:yield
    finally:initializer.forward=original


@torch.no_grad()
def run():
    torch.cuda.set_device(0);torch.set_num_threads(4)
    started=time.monotonic();out=ROOT/'diagnostic';out.mkdir(exist_ok=False)
    report=dict(status='IN_PROGRESS',optimizer_updates=0,formal_training=False,source_failed_job=88407,
        original_tolerance=dict(rtol=1e-4,atol=1e-5),diagnostic_only=True)
    def save():write(out/'REPORT.json',report)
    save()
    baseline,identity=load_a2()
    from .joint import Joint
    from .model import QueryModel,FeatureRenderer,make_config
    from native_scannet.core import model_input
    baseline.core.reconstruction.requires_grad_(True).train()
    selection=json.loads((ROOT/'reports/SELECTION.json').read_text())
    reconstruction=LiveReconstruction(baseline,selection['candidate'])
    c=make_config(ROOT,selection['candidate']);c.global_batch=8;torch.manual_seed(42)
    query=QueryModel(c,selection['candidate'],FeatureRenderer(baseline.metric_gs)).cuda().train()
    checkpoint=torch.load(selection['checkpoint'],map_location='cpu',weights_only=False)
    query.understanding.load_state_dict(checkpoint['understanding'],strict=True)
    model=Joint(reconstruction,query);del baseline,checkpoint;gc.collect();torch.cuda.empty_cache()
    blob=device_tree(load_blob(ROOT/'cache/train_000.pt',raw=True));frames=blob['frames']
    n=reconstruction.decoder.native;obs=frames[0]['native_observation']
    report.update(A2=identity,device=torch.cuda.get_device_name(0),torch_version=torch.__version__,
        original_tf32=dict(matmul=torch.backends.cuda.matmul.allow_tf32,cudnn=torch.backends.cudnn.allow_tf32),
        dropout_modules=[dict(name=name,p=m.p) for name,m in model.named_modules() if isinstance(m,torch.nn.Dropout) and m.p>0])
    # Isolate trainable SP pooling, frozen input reuse, and decoder separately.
    with torch.autocast('cuda',enabled=False):
        seed1=n.sp_initializer(obs['cloud'],obs['seed_input'])
        seed2=n.sp_initializer(obs['cloud'],obs['seed_input'])
    report['repeat_sp_initialization']=comparisons(tensor_fields(seed1),tensor_fields(seed2));save()
    def encode():
        n.vggt_encoder.row=obs['row']
        try:return n.forward_encoder(model_input(obs['row']).encoder)
        finally:n.vggt_encoder.row=None
    with torch.autocast('cuda',dtype=torch.bfloat16):
        latent1=encode();latent2=encode()
        fields=lambda x:{k:getattr(x,k) for k in ['keys','values','post_rgb_keys','post_rgb_values','eye_token','layer_weights'] if torch.is_tensor(getattr(x,k,None))}
        report['repeat_native_encoder']=comparisons(fields(latent1),fields(latent2))
        fixed1,tok1,_=reconstruction.decoder(latent1,obs['seed'])
        fixed2,tok2,_=reconstruction.decoder(latent1,obs['seed'])
        report['repeat_decoder_fixed_inputs']=dict(gs=difference(fixed1,fixed2),tokens=difference(tok1,tok2))
        n.anchor_seed=obs['seed'];native=scale_gs(n.forward_decoder(latent1).float())
        report['native_first_frame_same_inputs']=difference(native,fixed1)
        live1,_,_=reconstruction.decoder(latent1,seed1)
        live2,_,_=reconstruction.decoder(latent1,seed2)
        report['decoder_different_recomputed_seeds']=difference(live1,live2)
    n.anchor_seed=None;del seed1,seed2,latent1,latent2,fixed1,fixed2,tok1,tok2,native,live1,live2
    save();torch.cuda.reset_peak_memory_stats()
    a,ma=capture(model,frames,'sequence',True);b,mb=capture(model,frames,'sequence',True)
    c1,mc=capture(model,frames,'step',True);d,md=capture(model,frames,'step',True)
    report['BF16']=dict(sequence_repeat=compare_runs(a,b),step_repeat=compare_runs(c1,d),
        sequence_vs_step=compare_runs(a,c1),metadata=[ma,mb,mc,md]);save()
    del a,b,c1,d
    with replay_native_seed(model,frames):
        a,ma=capture(model,frames,'sequence',True);b,mb=capture(model,frames,'step',True)
    report['BF16_replayed_native_seed']=dict(sequence_vs_step=compare_runs(a,b),metadata=[ma,mb]);save();del a,b
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    a,ma=capture(model,frames,'sequence',False);b,mb=capture(model,frames,'step',False)
    report['FP32_tf32_off']=dict(sequence_vs_step=compare_runs(a,b),metadata=[ma,mb]);del a,b
    report.update(status='CAPTURED_NOT_PREFLIGHT_CERTIFIED',seconds=time.monotonic()-started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),optimizer_updates=0,
        original_joint_gate_unchanged=True,production_sources_unchanged=True)
    save();write(out/'COMPLETE.json',dict(status='CAPTURED',report=str(out/'REPORT.json'),
        preflight_passed=False,optimizer_updates=0,formal_training=False))


if __name__=='__main__':
    try:run()
    except Exception:
        out=ROOT/'diagnostic';out.mkdir(exist_ok=True)
        write(out/'FAILED.json',dict(status='FAILED',traceback=traceback.format_exc(),optimizer_updates=0));raise
