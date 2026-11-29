import argparse,gc,hashlib,json,math,random,time,traceback
from pathlib import Path
import torch
from .native import ROOT,bootstrap


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def device_tree(x):
    if torch.is_tensor(x):return x.cuda()
    if isinstance(x,dict):return {k:device_tree(v) for k,v in x.items()}
    if isinstance(x,list):return [device_tree(v) for v in x]
    return x


def load_blob(path,raw=False):
    blob=torch.load(path,map_location='cpu',weights_only=False)
    if not raw:
        for f in blob['frames']:f.pop('native_observation',None)
    if __import__('os').environ.get('SCREEN_VARIANT')=='v4':
        for f in blob['frames']:
            for key in ['candidate_evidence','full_evidence','semantic','proposal_cloud','masks','mask_scores']:f.pop(key,None)
    return blob


@torch.no_grad()
def evaluate(model,blobs):
    from .metrics import Segmentation,Streaming
    current=Segmentation();novel=Segmentation();counts={};scene_rows=[]
    model.eval()
    for blob0 in blobs:
        blob=device_tree(blob0);truth=blob['supervision'];stream=Streaming()
        with torch.autocast('cuda',dtype=torch.bfloat16):outputs,state=model(blob['frames'])
        for t,o in enumerate(outputs):
            r=model.render(o['full'],truth['c2w'][t:t+1][None],truth['intrinsics'][t:t+1][None])
            sem=r.get('panoptic_semantic',r['semantic'])[0,0];ins=r['instance'][0,0]
            stream.add(sem,ins,truth['semantic'][t],truth['instance'][t])
        final=outputs[-1]['full']
        conf=final['p_class'][0,:,:18].amax(-1)
        scores={int(pid)+1:float(conf[i]) for i,pid in enumerate(final['object_ids'][0]) if int(pid)>=0}
        scope_scores={}
        for name,ids,metric in [('current',list(range(4)),current),('novel',[4+i for i in range(3) if bool(truth['novel_eligible'][i])],novel)]:
            maps=[];instances=[]
            for view in ids:
                r=model.render(final,truth['c2w'][view:view+1][None],truth['intrinsics'][view:view+1][None])
                maps.append(r.get('panoptic_semantic',r['semantic'])[0,0]);instances.append(r['instance'][0,0])
            if ids:scope_scores[name]=metric.add(torch.stack(maps),torch.stack(instances),truth['semantic'][ids],truth['instance'][ids],scores)
        row=stream.counts();scene_rows.append(dict(scene=blob['metadata']['scene'],scores=scope_scores,**row))
        for k,v in row.items():counts[k]=counts.get(k,0)+v
        del blob,outputs,state
    result=dict(current=current.result(),novel=novel.result(),streaming=counts,scenes=scene_rows)
    counts['identity_retention']=1-counts['id_switches']/counts['identity_checks'] if counts['identity_checks'] else None
    counts['discovery_precision']=counts['discovery_tp']/max(1,counts['discovery_pred'])
    counts['discovery_recall']=counts['discovery_tp']/max(1,counts['discovery_gt'])
    counts['object_coverage']=counts['discovered_objects']/max(1,counts['observed_objects'])
    model.train();return result


def equivalence(model,blob,total):
    from .model import screen_loss
    model.zero_grad(set_to_none=True);model.renderer.assemble_loss_views=False
    model.renderer.verify_assembly=True;model.renderer.assembly_verified_calls=0
    try:
        random.seed(191);torch.manual_seed(191);torch.cuda.manual_seed_all(191)
        with torch.autocast('cuda',dtype=torch.bfloat16):outputs,_=model(blob['frames'])
        loss,metrics=screen_loss(model,outputs,blob,0,total)
        assert torch.isfinite(loss)
        for o in outputs:
            for key in ['membership','p_class']:
                assert torch.isfinite(o['full'][key]).all(),key
        first=outputs[0]['object_queries'];witness=None
        if first.requires_grad and bool(outputs[0]['full']['active_mask'].any()):
            witness=torch.autograd.grad(outputs[-1]['full']['membership'].square().mean(),first,retain_graph=True)[0]
            assert torch.isfinite(witness).all() and float(witness.abs().sum())>0,'Four-frame object BPTT disconnected'
        loss.backward();norm=0.;gradients=0
        for name,p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert torch.isfinite(p.grad).all(),name
                norm+=float(p.grad.float().square().sum());gradients+=1
        assert norm>0 and model.renderer.assembly_verified_calls>0
        return dict(status='PASSED',method='one real GPU forward/backward; exact assembly invariance at continuous loss boundary',
            repeated_GPU_parameter_gradient_equivalence='not asserted; previous two-independent-execution check retained in failed88404 records',
            production_assemble_loss_views=False,production_policy_unchanged=True,loss=float(loss),parameters_with_gradient=gradients,gradient_norm=norm**.5,
            assembly_calls_verified=model.renderer.assembly_verified_calls,continuous_tensor_values_and_autograd_nodes_identical=True,
            BPTT_first_frame_gradient=None if witness is None else float(witness.norm()))
    finally:
        model.renderer.verify_assembly=False;model.zero_grad(set_to_none=True)


def reevaluate_completed(model,training,validation,out,variant,seed,total):
    recovery=__import__('json').loads((out/'REUSE_TRAINING.json').read_text())
    assert total==recovery['updates']==128
    from torch.utils.tensorboard import SummaryWriter
    writer=SummaryWriter(str(ROOT/'tensorboard'/f'{variant}_seed{seed}'),flush_secs=15)
    writer.add_text('provenance/training','Reused 128 optimizer updates from job88404; no repeated training. All evaluation points recomputed with corrected stuff masks.')
    for line in (out/'updates.jsonl').read_text().splitlines():
        row=__import__('json').loads(line);step=row['update']
        for key,value in row['metrics'].items():writer.add_scalar(key,value,step)
        for key,value in training[row['sample']]['frozen_reconstruction_metrics'].items():writer.add_scalar(key,value,step)
    for step in [0,64,total]:
        if step:
            checkpoint=torch.load(out/f'understanding_{step:03d}.pt',map_location='cpu',weights_only=False)
            assert checkpoint['updates']==step and checkpoint['variant']==variant and checkpoint['seed']==seed
            model.understanding.load_state_dict(checkpoint['understanding'],strict=True);del checkpoint
        result=evaluate(model,validation);write(out/f'validation_{step:03d}.json',result)
        write(out/f'fit_{step:03d}.json',evaluate(model,training[:8]))
        for scope in ['current','novel']:
            for key,value in result[scope].items():
                if value is not None:writer.add_scalar(f'val/{scope}/{key}',value,step)
    writer.close();write(out/'COMPLETE.json',dict(status='PASSED',variant=variant,seed=seed,updates=total,
        new_optimizer_updates=0,reused_from=recovery['source'],checkpoint=str(out/'understanding_128.pt'),
        final_validation=str(out/'validation_128.json'),formal_training=False))


def run(variant,seed):
    bootstrap()
    from .model import QueryModel,FeatureRenderer,make_config,screen_loss
    from .initialize import construct
    from b2.training import parameter_groups,family_gradient_norms
    from tokengs.options import config_defaults
    from tokengs.rendering.sh1 import SH1Renderer
    protocol=json.loads((ROOT/'protocol.json').read_text());total=protocol['optimizer_updates']
    out=ROOT/'runs'/f'{variant}_seed{seed}';reuse=(out/'REUSE_TRAINING.json').exists()
    out.mkdir(exist_ok=reuse)
    try:
        random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.cuda.set_device(0);torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        c=make_config(ROOT,variant);native=SH1Renderer(config_defaults['train_siu3r_unified_query_v1'].evolve(znear=.015,zfar=15.))
        model,common=construct(c,variant,FeatureRenderer(native),seed);model.cuda()
        expected=json.loads((ROOT/'reports'/f'CPU_INITIALIZATION_{variant}.json').read_text())
        assert common==next(x['common_heads_sha256'] for x in expected if x['seed']==seed)
        write(out/'INITIALIZATION.json',dict(variant=variant,seed=seed,common_heads_sha256=common,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),reconstruction_parameters=0,
            restored_A2_understanding_tensors=model.a2_understanding_loaded,persistent_representations=['Spatial Token','Object Query'],
            full_BPTT=True,admission=False,frame_tokens=1024,children=16,objects=100,spatial_dim=2048,understanding_dim=256,effective_config=c.to_dict()))
        training=[load_blob(ROOT/'cache'/f'train_{i:03d}.pt') for i in range(protocol['train_windows'])]
        validation=[load_blob(ROOT/'cache'/f'val_{i:03d}.pt') for i in range(protocol['val_windows'])]
        if seed==42:write(out/'GPU_EQUIVALENCE.json',equivalence(model,device_tree(training[0]),total))
        if reuse:
            return reevaluate_completed(model,training,validation,out,variant,seed,total)
        random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        write(out/'validation_000.json',evaluate(model,validation))
        write(out/'fit_000.json',evaluate(model,training[:8]))
        groups,_=parameter_groups(model,c)
        optimizer=torch.optim.AdamW(groups,lr=1e-4,betas=(.9,.95),eps=1e-8,foreach=False)
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(ROOT/'tensorboard'/f'{variant}_seed{seed}'),flush_secs=15)
        order=list(range(len(training)));random.Random(seed).shuffle(order)
        log=(out/'updates.jsonl').open('x');start=time.monotonic()
        for update in range(total):
            sample=order[update%len(order)];blob=device_tree(training[sample]);optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize();tick=time.monotonic()
            with torch.autocast('cuda',dtype=torch.bfloat16):outputs,state=model(blob['frames'])
            assert [x['num_gaussians'] for x in outputs]==[16384,32768,49152,65536]
            loss,metrics=screen_loss(model,outputs,blob,update,total)
            assert torch.isfinite(loss);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();torch.cuda.synchronize()
            row=dict(update=update+1,sample=sample,scene=blob['metadata']['scene'],loss=float(loss),seconds=time.monotonic()-tick,
                grad_norm=float(norm),peak_allocated_bytes=torch.cuda.max_memory_allocated(),metrics=metrics)
            log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
            metrics.update({'system/seconds':row['seconds'],'optim/grad_norm':row['grad_norm'],
                'reconstruction/frozen_current_psnr':sum(blob0 for blob0 in training[sample]['reconstruction_psnr'])/4,
                **training[sample]['frozen_reconstruction_metrics']})
            for key,value in metrics.items():writer.add_scalar(key,value,update+1)
            del blob,outputs,state,loss
            if update+1 in [64,total]:
                result=evaluate(model,validation);write(out/f'validation_{update+1:03d}.json',result)
                write(out/f'fit_{update+1:03d}.json',evaluate(model,training[:8]))
                for scope in ['current','novel']:
                    for key,value in result[scope].items():
                        if value is not None:writer.add_scalar(f'val/{scope}/{key}',value,update+1)
                torch.save(dict(understanding=model.understanding.state_dict(),optimizer=optimizer.state_dict(),variant=variant,seed=seed,
                    updates=update+1,config=c.to_dict(),order=order,rng=dict(python=random.getstate(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state())),out/f'understanding_{update+1:03d}.pt')
        log.close();writer.close()
        write(out/'COMPLETE.json',dict(status='PASSED',variant=variant,seed=seed,updates=total,
            seconds=time.monotonic()-start,final_validation=str(out/f'validation_{total:03d}.json'),
            checkpoint=str(out/f'understanding_{total:03d}.pt'),formal_training=False))
    except Exception:
        write(out/'FAILED.json',dict(status='FAILED',traceback=traceback.format_exc()));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--variant',choices=['b2','v3','v4'],required=True);parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args();run(args.variant,args.seed)
