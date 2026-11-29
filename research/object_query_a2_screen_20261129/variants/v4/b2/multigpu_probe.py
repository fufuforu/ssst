"""Eight-rank V4 foreach=False memory/synchronization probe; no automatic formal training."""
import argparse,datetime,hashlib,json,os,socket,time,traceback
from pathlib import Path
import torch
import torch.distributed as dist
from .source_location import install
install()
from .config import Config
from .factory import build
from .data import Dataset,move_batch
from .losses import sequence_loss
from .training import parameter_groups,average_gradients,aggregate_scalars


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def sampled_parameters(model):
    values=[torch.cat((p.detach().flatten()[:8],p.detach().flatten()[-8:])).float() for p in model.parameters() if p.requires_grad]
    data=torch.cat(values).cpu()
    return hashlib.sha256(data.numpy().tobytes()).hexdigest(),data


def memory(stage):
    torch.cuda.synchronize()
    row=dict(stage=stage,allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
             peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    torch.cuda.reset_peak_memory_stats()
    return row


def probe_indices(size,rank):
    if size<16 or not 0<=rank<8:raise ValueError('Requires at least sixteen windows and eight valid ranks')
    if rank==0:return [0,7] # Exact same control windows as the single-GPU test.
    order=torch.randperm(size,generator=torch.Generator().manual_seed(42)).tolist()
    others=[index for index in order if index not in (0,7)]
    return [others[rank-1],others[7+rank-1]]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True,type=Path);a=parser.parse_args()
    root=a.root;out=root/'probe';out.mkdir(exist_ok=True)
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
    assert world==8,'This probe is defined as global batch8 on eight ranks'
    if (out/'STARTED.json').exists():raise RuntimeError('Refuse to replay an existing probe')
    torch.cuda.set_device(local);start=time.monotonic();writer=None
    hardware=dict(rank=rank,local_rank=local,node=socket.gethostname(),gpu=torch.cuda.get_device_name(local),
                  total_memory_bytes=torch.cuda.get_device_properties(local).total_memory)
    try:
        dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=15))
        c=Config(**json.loads((root/'config.json').read_text()))
        assert c.global_batch==world and (c.tokens_per_frame,c.children,c.max_objects)==(1024,16,100)
        model=build(c,'cuda',out/f'INITIALIZATION_rank{rank}.json');model.train()
        initial_memory=memory('initialization')
        groups,_=parameter_groups(model,c)
        parameters=[p for p in model.parameters() if p.requires_grad]
        from torch.distributed.optim import ZeroRedundancyOptimizer
        optimizer=ZeroRedundancyOptimizer(groups,optimizer_class=torch.optim.AdamW,
            lr=c.learning_rate,betas=(.9,.95),eps=1e-8,foreach=False)
        assert all(group['foreach'] is False for group in optimizer.optim.param_groups)
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
        dataset=Dataset(root/'sequence_manifest.json','train',root/'data_cache',c)
        indices=probe_indices(len(dataset),rank)
        total=((len(dataset)+c.global_batch-1)//c.global_batch)*c.epochs
        if rank==0:
            from torch.utils.tensorboard import SummaryWriter
            writer=SummaryWriter(str(root/'tensorboard/probe'))
            write(out/'STARTED.json',dict(world_size=world,global_batch=c.global_batch,accumulation=1,
                optimizer='ZeroRedundancyOptimizer(AdamW, foreach=False)',full_BPTT=True,tokens_per_frame=1024,children=16,
                max_objects=100,loss_schedule_indices=[101,2000],actual_optimizer_updates=2,formal_submitted=False,
                checkpoint_policy='none: memory probe',quality_gate=False))
        reports=[];grad_seen=set()
        log=(out/f'updates_rank{rank}.jsonl').open('x')
        before_hash,_=sampled_parameters(model)
        hashes=[None]*world;dist.all_gather_object(hashes,before_hash)
        assert len(set(hashes))==1,'Initial parameter samples differ across ranks'
        for iteration,(index,schedule_index) in enumerate(zip(indices,[101,2000])):
            optimizer.zero_grad(set_to_none=True);batch=move_batch(dataset[index],'cuda')
            phases=[memory('iteration_start')]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs,state=model(batch['inputs']['images'][None],batch['inputs']['intrinsics'][None],schedule_index)
            assert len(outputs)==4
            phases.append(memory('model_forward'))
            loss,metrics=sequence_loss(model,outputs,batch,perceptual,schedule_index,total,diagnostic=True)
            phases.append(memory('loss_forward'))
            finite=torch.tensor(int(torch.isfinite(loss)),device='cuda');dist.all_reduce(finite,op=dist.ReduceOp.MIN)
            assert int(finite)==1,'Nonfinite loss on at least one rank'
            loss.backward();phases.append(memory('backward'))
            average_gradients(parameters,world);phases.append(memory('gradient_sync'))
            grad_norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            for name in ['decoder.blocks','decoder.color_blocks','understanding.object_decoder','understanding.token_key','understanding.visible']:
                value=sum(float(p.grad.float().square().sum()) for p in model.get_submodule(name).parameters() if p.grad is not None)**.5
                metrics['gradient/'+name]=value
                if value>0:grad_seen.add(name)
            initial_grad=model.understanding.initial.grad
            assert initial_grad is not None and bool(torch.isfinite(initial_grad).all()) and float(initial_grad.float().norm())>0
            metrics['gradient/understanding.initial']=float(initial_grad.float().norm())
            _,before=sampled_parameters(model)
            for group in optimizer.param_groups:group['lr']=c.learning_rate # Same LR as single-GPU preflight 88312
            optimizer.step();phases.append(memory('optimizer_step'))
            digest,after=sampled_parameters(model)
            delta=float((after-before).abs().max());assert delta>0,'No sampled model parameter changed'
            hashes=[None]*world;dist.all_gather_object(hashes,digest)
            assert len(set(hashes))==1,'Post-update sampled parameters differ across ranks'
            state_bytes=sum(v.numel()*v.element_size() for item in optimizer.optim.state.values() for v in item.values() if torch.is_tensor(v))
            metrics['optim/grad_norm']=float(grad_norm)
            global_metrics=aggregate_scalars({k:[v] for k,v in metrics.items()},torch.device('cuda',local),world)
            row=dict(rank=rank,iteration=iteration+1,sample_index=index,scene=batch['metadata']['scene'],schedule_index=schedule_index,
                loss=float(loss.detach()),phases=phases,optimizer_state_bytes=state_bytes,optimizer_foreach=False,
                sampled_parameter_delta_max=delta,sampled_parameters_equal_across_all_ranks=True,
                frames=[dict(tokens=o['num_tokens'],gaussians=o['num_gaussians'],objects=int(o['full']['active_mask'].sum())) for o in outputs])
            log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();reports.append(row)
            if writer:
                for k,v in global_metrics.items():writer.add_scalar(k,v,iteration+1)
                writer.flush()
            print(json.dumps(dict(event='multigpu_update',rank=rank,iteration=iteration+1,loss=row['loss'],
                peak_gib=max(s['peak_allocated_bytes'] for s in phases)/1024**3)),flush=True)
            del outputs,state,loss,batch,before,after
            optimizer.zero_grad(set_to_none=True)
        log.close()
        required={'decoder.blocks','decoder.color_blocks','understanding.object_decoder','understanding.token_key'}
        assert not (required-grad_seen),sorted(required-grad_seen)
        receipt=dict(status='PASSED',hardware=hardware,optimizer_updates=len(reports),initialization_memory=initial_memory,
            iterations=reports,gradient_families=sorted(grad_seen),seconds=time.monotonic()-start)
        write(out/f'COMPLETE_rank{rank}.json',receipt)
        all_receipts=[None]*world;dist.all_gather_object(all_receipts,receipt)
        if rank==0:
            result=dict(status='PASSED',world_size=world,global_batch=8,full_BPTT=True,optimizer_updates=2,
                optimizer='ZeRO optimizer-state sharding; replicated parameters and gradients',foreach=False,loss_schedule_indices=[101,2000],
                max_peak_allocated_bytes=max(max([q['initialization_memory']['peak_allocated_bytes']]+[s['peak_allocated_bytes'] for it in q['iterations'] for s in it['phases']]) for q in all_receipts),
                sampled_parameter_parity='PASSED across all eight ranks after each update',ranks=all_receipts,
                quality_gate=False,formal_training_submitted=False,seconds=time.monotonic()-start)
            write(out/'COMPLETE.json',result)
            if writer:
                for q in all_receipts:
                    for it in q['iterations']:
                        for phase in it['phases']:
                            for key in ['allocated_bytes','peak_allocated_bytes','reserved_bytes','peak_reserved_bytes']:
                                writer.add_scalar(f'memory/rank{q["hardware"]["rank"]}/{phase["stage"]}/{key}',phase[key],it['iteration'])
                writer.flush()
            print(json.dumps({k:v for k,v in result.items() if k!='ranks'}),flush=True)
        dist.barrier()
    except Exception:
        write(out/f'FAILED_rank{rank}.json',dict(status='FAILED',hardware=hardware,traceback=traceback.format_exc(),
            phases_completed=locals().get('phases',[]),iteration=locals().get('iteration'),sample_index=locals().get('index'),
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start))
        raise
    finally:
        if writer:writer.close()
        if dist.is_initialized():dist.destroy_process_group()

if __name__=='__main__':main()
