from pathlib import Path
import sys,os,json,time,argparse,traceback,datetime,gc
import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.optim import ZeroRedundancyOptimizer
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
from frozen_common import *
from streamid.data import SequenceDataset,move_batch,sha
from streamid.training import step
from streamid.formal_train import average_gradients,aggregate,write
from streamid.recipe import parameter_groups
from streamid.logging import Logger
from streamid.checkpoint_shards import cpu,atomic_save,atomic_json

def save(run,model,optimizer,current,epoch,offset,baseline):
    rank=dist.get_rank();world=dist.get_world_size()
    optimizer.zero_grad(set_to_none=True)
    directory=run/'checkpoints'/f'step_{current:06d}';directory.mkdir(parents=True,exist_ok=True)
    names={id(p):n for n,p in model.named_parameters()}
    partition=[[names[id(p)] for p in g['params']] for g in optimizer.optim.param_groups]
    assert all(is_new(n) for group in partition for n in group)
    atomic_save(dict(optimizer=cpu(optimizer.optim.state_dict()),partition=partition,rng=cpu(rng()),step=current,epoch=epoch,offset=offset,rank=rank,world=world),directory/f'rank{rank}.pt')
    if rank==0:atomic_save(dict(new_model=new_state(model),step=current,arm=model.ome.variant,baseline_digest=baseline,initialization_job=89557,initialization_step=4172),directory/'new_modules.pt')
    dist.barrier()
    if rank==0:atomic_json(dict(step=current,epoch=epoch,offset=offset,budget=4172,directory=str(directory),world=world,only_new_modules=True,baseline_digest=baseline),run/'CHECKPOINT.json')
    dist.barrier()

def resume(run,model,optimizer,baseline):
    rank=dist.get_rank();receipt=json.loads((run/'CHECKPOINT.json').read_text());assert receipt['world']==8 and receipt['baseline_digest']==baseline
    directory=Path(receipt['directory']);checkpoint=torch.load(directory/'new_modules.pt',map_location='cpu',weights_only=False)
    assert checkpoint['baseline_digest']==baseline
    expected={n for n in model.state_dict() if is_new(n)};assert set(checkpoint['new_model'])==expected
    model.load_state_dict(checkpoint['new_model'],strict=False)
    local=torch.load(directory/f'rank{rank}.pt',map_location='cpu',weights_only=False)
    names={id(p):n for n,p in model.named_parameters()};partition=[[names[id(p)] for p in g['params']] for g in optimizer.optim.param_groups]
    assert partition==local['partition'];optimizer.optim.load_state_dict(local['optimizer']);restore(local['rng'])
    return receipt['step'],receipt['epoch'],receipt['offset']

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['R2','R3'],required=True);p.add_argument('--stage',choices=['gate','train'],required=True);a=p.parse_args()
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(4)
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=15))
    run=R/('validation' if a.stage=='gate' else 'run')/a.arm;run.mkdir(parents=True,exist_ok=True)
    current=0;logger=None
    try:
        assert not (run/'COMPLETE.json').exists()
        if a.stage=='train':
            for arm in ['R2','R3']:
                for k in range(8):
                    g=json.loads((R/'validation'/arm/f'GATE_rank{k}.json').read_text());assert g['passed'] and g['original_parameters_bitwise_unchanged'] and g['source_seal']==sha(R/'SOURCE_SHA256SUMS')
        protocol=json.loads((R/'DATA_PROTOCOL.json').read_text());assert sha(protocol['manifest'])==protocol['sha256']
        dataset=SequenceDataset(protocol['manifest'],'train',R/'runtime/cache/data')
        sampler=DistributedSampler(dataset,num_replicas=8,rank=rank,shuffle=True,seed=42,drop_last=False)
        assert len(dataset)==8337 and len(sampler)*4==4172
        model=load_model(a.arm);configure_frozen(model,True)
        parameters=[p for p in model.parameters() if p.requires_grad]
        names=[n for n,p in model.named_parameters() if p.requires_grad]
        assert names and all(is_new(n) for n in names)
        baseline=frozen_digest(model)
        before={n:v.detach().cpu().clone() for n,v in model.state_dict().items() if is_new(n)}
        write(run/f'PARAMETER_FREEZE_rank{rank}.json',dict(passed=True,trainable_names=names,trainable_parameters=sum(p.numel() for p in parameters),frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),original_OME_frozen=True,decoder_parameters_frozen=True,decoder_autograd_enabled=True,baseline_digest=baseline,teacher_parameters_frozen=all(not p.requires_grad for p in model.backbone.teacher.parameters())))
        optimizer=ZeroRedundancyOptimizer(parameter_groups(model),optimizer_class=torch.optim.AdamW,lr=1e-4,betas=(.9,.95),eps=1e-8,foreach=False)
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
        epoch0=offset=0
        if a.stage=='train' and (run/'CHECKPOINT.json').exists():current,epoch0,offset=resume(run,model,optimizer,baseline)
        model.audit_frozen_gradients=a.stage=='gate'
        head_grads=[]
        def watch(module,args,output):
            if output.requires_grad:
                output.register_hook(lambda grad:head_grads.append(float(grad.detach().float().norm())))
        hooks=[model.reconstruction.geometry_head.register_forward_hook(watch),model.reconstruction.appearance_head.register_forward_hook(watch)]
        if rank==0:
            logger=Logger(run,resume_step=current if current else None)
            write(run/'STARTED.json',dict(stage=a.stage,arm=a.arm,training='new modules only',initialization_job=89557,initialization_step=4172,budget=4172,epochs=4,world=8,train_windows=8337,config=model.c.to_dict(),original_parameters_frozen=True,only_new_modules_optimized=True,baseline_digest=baseline,source_seal=sha(R/'SOURCE_SHA256SUMS')))
        
        if current==0:seed()
        start=time.time();compression_steps=render_grad_steps=0
        for epoch in range(epoch0,4):
            sampler.set_epoch(epoch)
            for position,index in enumerate(sampler):
                if epoch==epoch0 and position<offset:continue
                batch=move_batch(dataset[index],'cuda');head_grads.clear()
                schedule_index=[0,1400,2100][current] if a.stage=='gate' else current
                row,details=step(model,batch,optimizer,perceptual,gradient_sync=lambda:average_gradients(parameters,8),update_index=schedule_index,total_updates=4172,rgb_gradient_audit=False)
                current+=1
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                assert all(is_new(n) for n,p in model.named_parameters() if p.requires_grad)
                generated=row.get('ome/generated_tokens',0)>0
                if generated:
                    assert row['grad/ome']>0
                    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.ome.fusion.group_encoder.parameters())
                    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.ome.anchor_query.parameters())
                    assert any(v>0 for v in head_grads),'Frozen decoder lost input gradient'
                    render_grad_steps+=1
                compression_steps+=int(row['memory/num_reconstruction_tokens']<2048)
                row.update({'frozen/original_gradients_absent':1.,'frozen/decoder_output_grad_L2':sum(head_grads),'frozen/new_parameters_only':1.,'grad/new_fusion_group_encoder':sum(float(p.grad.float().square().sum()) for p in model.ome.fusion.group_encoder.parameters() if p.grad is not None)**.5})
                if a.stage=='gate':write(run/f'STEP_{current}_rank{rank}.json',dict(passed=True,step=current,index=index,metrics=row,objects=model.ome.last_objects))
                merged=aggregate(row)
                if logger:logger.add(current,dict(merged,epoch=epoch+1,elapsed_seconds=time.time()-start))
                del batch,details,row
                if a.stage=='gate' and current==3:break
                if a.stage=='train' and (current==1 or current%250==0 or position+1==len(sampler)):
                    ne,no=(epoch+1,0) if position+1==len(sampler) else (epoch,position+1)
                    save(run,model,optimizer,current,ne,no,baseline)
            if a.stage=='gate':break
        for h in hooks:h.remove()
        final=frozen_digest(model);assert final==baseline,'Frozen original tensors changed'
        changed=[n for n,v in model.state_dict().items() if is_new(n) and not torch.equal(v.cpu(),before[n])]
        observed=torch.tensor([compression_steps,render_grad_steps],device='cuda');dist.all_reduce(observed)
        if a.stage=='gate':
            assert (observed>0).all()
            if render_grad_steps:assert any(n.startswith('ome.anchor_query.') for n in changed) and any(n.startswith('ome.fusion.group_encoder.') for n in changed)
            save(run,model,optimizer,3,0,3,baseline)
            expected={n:v.detach().cpu().clone() for n,v in model.state_dict().items() if is_new(n)}
            restored,_,_=resume(run,model,optimizer,baseline);assert restored==3
            assert all(torch.equal(v.cpu(),expected[n]) for n,v in model.state_dict().items() if is_new(n))
            optimizer.zero_grad(set_to_none=True);del optimizer;model.zero_grad(set_to_none=True);model.requires_grad_(False);gc.collect();torch.cuda.empty_cache()
            from eval_retoken import evaluate_case,short_sequence
            model.eval();report=evaluate_case(model,short_sequence(rank),a.arm,perceptual)
            assert report['status']=='COMPLETED'
            if a.arm=='R2':
                total=report['frames'][-1]['cumulative_tokens'];model.ome.variant='R1'
                control=evaluate_case(model,short_sequence(rank),'R1_at_R2_weights',perceptual)
                assert total==control['frames'][-1]['cumulative_tokens'];model.ome.variant=a.arm
            assert frozen_digest(model)==baseline
            write(run/f'GATE_rank{rank}.json',dict(passed=True,arm=a.arm,rank=rank,world=8,steps=3,original_parameters_bitwise_unchanged=True,original_parameters_gradient_absent=True,new_parameters_changed=changed,actual_compressed_steps_all_ranks=int(observed[0]),actual_render_gradient_steps_all_ranks=int(observed[1]),frozen_decoder_and_renderer_gradients_verified=True,optimizer_only_new_modules=True,checkpoint_roundtrip=True,real_RGB_runtime_LPIPS=True,GPU=torch.cuda.get_device_name(),source_seal=sha(R/'SOURCE_SHA256SUMS')))
        else:
            assert current==4172
            write(run/f'TRAIN_COMPLETE_rank{rank}.json',dict(passed=True,arm=a.arm,rank=rank,updates=4172,original_parameters_bitwise_unchanged=True,baseline_digest=baseline,changed_new_tensors=changed))
        dist.barrier()
        if rank==0:write(run/'COMPLETE.json',dict(status='PASSED' if a.stage=='gate' else 'COMPLETED',arm=a.arm,updates=current,world=8,training='new modules only',original_parameters_bitwise_unchanged=True,source_seal=sha(R/'SOURCE_SHA256SUMS')))
    except BaseException:
        write(run/f'FAILED_rank{rank}.json',dict(step=current,traceback=traceback.format_exc()));raise
    finally:
        if logger:logger.close()
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()
