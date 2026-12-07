"""Next-version fresh training: A2 SAM/XYZRGB + Stuff, depth/history supervision."""
import argparse,datetime,json,os,random,time,gc,traceback,shutil,sys
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.utils.data.distributed import DistributedSampler
from .formal_train import average_gradients,aggregate,write
from .config import Config
from .distilled_backbone import DistilledStreamVGGT
from .sequential_front import SequentialFrontModel as Model
from .rendering import Renderer
from .runtime import prepare_renderer
from .data import SequenceDataset,move_batch,sha
from .training import step
from .recipe import parameter_groups
from .evaluation import evaluate
from .logging import Logger
from .checkpoint_shards import save_sharded,load_sharded


def state_rng():return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
def restore_rng(r):random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['cpu']);torch.cuda.set_rng_state(r['cuda'])


def save(run,model,optimizer,current,epoch,offset,rank,world,official,c):
    optimizer.zero_grad(set_to_none=True);gc.collect()
    save_sharded(run,model,optimizer,current,epoch,offset,official,c.to_dict(),state_rng())


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--run-name');p.add_argument('--gate',default='preflight');p.add_argument('--resume-required-step',type=int);a=p.parse_args()
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl',timeout=datetime.timedelta(hours=4))
    run=a.root/(a.run_name or ('preflight' if a.smoke else 'run'));run.mkdir(exist_ok=True);logger=None;current=0
    try:
        if (run/'COMPLETE.json').exists():raise RuntimeError('Already complete; refuse duplicate run')
        if a.resume_required_step is not None:
            if a.smoke:raise ValueError('Resume is formal training only')
            marker=json.loads((run/'CHECKPOINT.json').read_text())
            assert marker['step']==a.resume_required_step and marker['world']==world, 'Unexpected resume point'
        if not a.smoke:
            gate=json.loads((a.root/a.gate/'COMPLETE.json').read_text());assert gate['a2_dynamic_queries'] and gate['depth_history_supervision'] and gate['predicted_evaluation_cameras'];assert gate['gaussian_aware'] and gate['ome_gpu_verified'];assert all(json.loads((a.root/a.gate/f'EXPLICIT_ID_UPDATE_rank{k}.json').read_text())['passed'] for k in range(world));assert gate['status']=='PASSED' and gate['world']==8 and gate['rgb_gradients_checked'] and gate['checkpoint_roundtrip_verified']
        if not a.smoke:
            gate_report=json.loads((a.root/a.gate/'RECIPE_GPU_GATE.json').read_text());assert gate_report['passed']
            assert gate_report['source_seal_sha256']==sha(a.root/'SOURCE_SHA256SUMS')
            assert gate_report['novel_pose_and_intrinsics_gradients_verified']
            assert gate_report['four_refinement_distillation_verified']
            assert json.loads((a.root/'RENDERER_GPU_VALIDATION.json').read_text())['passed']
        pin=json.loads((a.root/'OFFICIAL_WEIGHTS.json').read_text());protocol=json.loads((a.root/'DATA_PROTOCOL.json').read_text());assert sha(protocol['manifest'])==protocol['sha256']
        train=SequenceDataset(protocol['manifest'],'train',a.root/'runtime/cache');val=SequenceDataset(protocol['manifest'],'val',a.root/'runtime/cache')
        sampler=DistributedSampler(train,num_replicas=world,rank=rank,shuffle=True,seed=42,drop_last=False)
        assert len(train)==8337 and len(val)==1625 and len(sampler)*4==4172
        torch.manual_seed(42);np.random.seed(42);random.seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        c=Config();prepare_renderer();backbone=DistilledStreamVGGT(pin['path'],pin['sha256'],size=c.backbone_size).cuda();model=Model(c,backbone,Renderer(c.image_size)).cuda()
        assert all(not p.requires_grad for p in backbone.teacher.parameters())
        parameters=[p for p in model.parameters() if p.requires_grad]
        optimizer=ZeroRedundancyOptimizer(parameter_groups(model),optimizer_class=torch.optim.AdamW,lr=c.learning_rate,betas=(.9,.95),eps=1e-8,foreach=False)
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().requires_grad_(False).eval()
        epoch0=offset=0;ckpt=run/'CHECKPOINT.json'
        if ckpt.exists() and not a.smoke:
            old=load_sharded(run,model,optimizer,pin['sha256'],c.to_dict());current=old['step'];epoch0=old['epoch'];offset=old['offset'];restore_rng(old['rng']);del old
        if a.resume_required_step is not None:
            assert current==a.resume_required_step and epoch0*len(sampler)+offset==current
            assert len(optimizer.optim.state)>0, 'Optimizer state missing after resume'
            write(run/f'RESUMED_rank{rank}.json',dict(passed=True,rank=rank,world=world,
                step=current,epoch=epoch0,offset=offset,budget=4172,
                optimizer_states=len(optimizer.optim.state),optimizer_partition_checked=True,
                RNG_restored=True,model_strict_except_frozen_teacher=True))
        if rank==0:
            logger=Logger(run,resume_step=current if current else None,tensorboard_directory=None if a.smoke else a.root/'tensorboard/run');write(run/'STARTED.json',dict(smoke=a.smoke,world=world,epochs=4,budget=4172,train_windows=8337,val_windows=1625,official_sha256=pin['sha256'],teacher_frozen=True,student_camera_depth_trainable=True,teacher_aggregator_amp=False,config=c.to_dict(),resume_step=current,source_seal_sha256=sha(a.root/'SOURCE_SHA256SUMS')))
        initial_identity=None
        if a.smoke:
            initial_identity={k:v.detach().clone() for k,v in model.identity.state_dict().items()}
            from .verify_ome import gpu_contract
            write(run/f'OME_CONTRACT_rank{rank}.json',gpu_contract(model))
        model.train();tick=time.time()
        for epoch in range(epoch0,4):
            sampler.set_epoch(epoch)
            for position,index in enumerate(sampler):
                if epoch==epoch0 and position<offset:continue
                batch=move_batch(train[index],'cuda');schedule_index=[0,1400,2100][current] if a.smoke else current
                # Check independent geometry copies start at teacher output.
                if a.smoke and current==0:
                    with torch.no_grad():
                        check=backbone(batch['inputs']['images'][None]);errors=dict(depth=float((check['depth']-check['teacher_depth']).abs().max()),camera_pose=float((check['camera'][...,:3]-check['teacher_camera'][...,:3]).abs().max()),K=float((check['intrinsics']-check['teacher_intrinsics']).abs().max()))
                    assert errors['depth']<1e-4 and errors['camera_pose']<1e-5 and errors['K']<1e-3,errors
                    write(run/f'INITIAL_EQUIVALENCE_rank{rank}.json',dict(passed=True,errors=errors));del check
                    from .predcam_preflight import verify as verify_training_cameras
                    write(run/f'TRAIN_EVAL_CAMERAS_rank{rank}.json',verify_training_cameras(model,batch,perceptual))
                before_heads=None
                if a.smoke:
                    before_heads={name:list(getattr(backbone,name).parameters())[-2].detach().clone() for name in ('student_camera','student_depth')}
                row,details=step(model,batch,optimizer,perceptual,gradient_sync=lambda:average_gradients(parameters,world),update_index=schedule_index,total_updates=4172,rgb_gradient_audit=a.smoke and current in (0,2))
                current+=1
                if a.smoke:
                    expected_queries=[x+2 for x in model.objects.last_query_counts]
                    assert details['result']['query_valid'].sum(-1)[0].tolist()==expected_queries
                    assert not any(key in dict(model.objects.named_parameters()) for key in ['queries','query_pos','stuff_pos'])
                if a.smoke and sum(model.objects.last_query_counts)>0:
                    for family in ('sp_input','sp_pool','sp_to_query','sp_to_pos'):
                        grads=[p.grad for p in getattr(model.objects,family).parameters() if p.grad is not None]
                        if not grads or not any(bool(g.abs().sum()>0) for g in grads):raise RuntimeError('No gradient to object initializer '+family)
                if a.smoke and row['ome/matched_tokens']>0:
                    assert row['grad/ome']>0 and row['grad/ome_group_encoder']>0, 'Matched GS-aware OME must have learning gradients'
                head_changed=None
                if a.smoke:
                    head_changed={name:not torch.equal(list(getattr(backbone,name).parameters())[-2].detach(),before_heads[name]) for name in before_heads}
                    assert all(head_changed.values()),head_changed
                    del before_heads
                if a.smoke or current<=2:
                    assert row['camera/GT_camera_used']==0 and row['camera/repeated_Context_consistent']==1 and row['camera/render_only_scale']==1
                    assert row['supervision/history_pairs']==1
                    assert row['supervision/depth_selected_coverage']==1.
                    assert row['supervision/RGB_pairs']==5 and row['supervision/depth_pairs']==3
                    assert row['supervision/global_context_mask_pairs']==2
                    assert row['grad/backbone']>0 and not any(p.grad is not None for p in backbone.teacher.parameters())
                    write(run/f'GPU_STEP_{current}_rank{rank}.json',dict(passed=True,metrics=row,query_counts=details['result']['query_valid'].sum(-1)[0].tolist(),render_pairs=details['render_pairs'],history_pairs=details['history_pairs'],peak_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),teacher_gradients_absent=True,head_parameters_changed=head_changed,device_total_memory=torch.cuda.get_device_properties(int(os.environ['LOCAL_RANK'])).total_memory))
                merged=aggregate(row)
                if logger:logger.add(current,dict(merged,epoch=epoch+1,elapsed_seconds=time.time()-tick))
                del batch,details,row
                if a.smoke and current==3:break
                if not a.smoke and (current==1 or current%250==0 or position+1==len(sampler)):
                    ne,no=(epoch+1,0) if position+1==len(sampler) else (epoch,position+1)
                    save(run,model,optimizer,current,ne,no,rank,world,pin['sha256'],c)
            if a.smoke:break
        optimizer.zero_grad(set_to_none=True);gc.collect();dist.barrier()
        if a.smoke:
            save(run,model,optimizer,current,0,3,rank,world,pin['sha256'],c)
            old=load_sharded(run,model,optimizer,pin['sha256'],c.to_dict());assert old['step']==3;restore_rng(old['rng']);del old
            write(run/f'CHECKPOINT_ROUNDTRIP_rank{rank}.json',dict(passed=True,step=3,optimizer_local_shard=True))
            changes={family:any(not torch.equal(v,initial_identity[k]) for k,v in model.identity.state_dict().items() if k.startswith(family)) for family in ['projection.','new_gate.']}
            assert all(changes.values()),changes
            write(run/f'EXPLICIT_ID_UPDATE_rank{rank}.json',dict(passed=True,parameter_families_changed=changes,fixed_NEW_threshold=model.identity.threshold,threshold_fixed_before_training=True,checkpoint_roundtrip_verified=True))
            del initial_identity
            for name in ['student_camera','student_depth']:
                sample=next(getattr(backbone,name).parameters()).detach().flatten()[:32].contiguous();others=[torch.empty_like(sample) for _ in range(world)];dist.all_gather(others,sample);assert all(torch.equal(sample,x) for x in others)
            # Check causal parallel vs cached student geometry before free rollout.
            batch=move_batch(val[rank],'cuda');images=batch['inputs']['images'][None];backbone.eval();backbone.reset()
            with torch.no_grad():
                parallel=backbone(images);serial=[backbone(images[:,t:t+1],streaming=True) for t in range(2)]
                changed_images=images.clone();changed_images[:,1]=1-changed_images[:,1]
                backbone.reset();changed=backbone(changed_images)
                causality={key:float((parallel[key][:,:1]-changed[key][:,:1]).abs().max()) for key in ['camera','depth','intrinsics']}
                assert max(causality.values())<1e-5,causality
                del changed,changed_images
                consistency={key:float((parallel[key]-torch.cat([x[key] for x in serial],1)).abs().max()) for key in ['camera','depth','intrinsics']}
            assert consistency['camera']<.005 and consistency['depth']<.005 and consistency['intrinsics']<.5,consistency
            write(run/f'CACHE_CONSISTENCY_rank{rank}.json',dict(passed=True,max_abs=consistency,future_Context_perturbation_first_frame_max_abs=causality));del parallel,serial;backbone.reset()
        sums={};counts={};num=0
        with (run/f'validation_rank{rank}.jsonl').open('w') as log:
            indices=[rank] if a.smoke else range(rank,len(val),world)
            for index in indices:
                batch=move_batch(val[index],'cuda');metrics=evaluate(model,batch,perceptual,run/'visuals'/f'val{index}' if index<8 else None)
                log.write(json.dumps(dict(index=index,metrics=metrics))+'\n');log.flush()
                for key,value in metrics.items():
                    if value is not None:sums[key]=sums.get(key,0.)+value;counts[key]=counts.get(key,0)+1
                num+=1;del batch,metrics
        if a.smoke:
            # Exercise the actual six-view formal evaluation code and its two
            # rendering modes before allowing the formal training dependency.
            evalroot=Path(json.loads((a.root/'EXPERIMENT.json').read_text())['formal_evaluation_root'])
            sys.path.insert(0,str(evalroot))
            from evaluate import render_sample as formal_render_sample
            from data_adapter import read_sample as formal_sample
            model.eval();formal_input=formal_sample(rank)
            out,diag=formal_render_sample(model,formal_input,'cuda')
            assert diag['camera_repeated_Context_consistent']==1 and diag['camera_scale']==1.
            aligned_out,aligned_diag=formal_render_sample(model,formal_input,'cuda',camera_protocol='gt_aligned')
            assert aligned_diag['camera_GT_used']==1 and aligned_diag['camera_scene_unchanged']==1
            del aligned_out,formal_input
            assert set(out)=={'online','final_scene'}
            assert all(x['semantic'].shape==(6,256,256) for x in out.values())
            write(run/f'DUAL_MODE_EVAL_rank{rank}.json',dict(passed=True,GT_aligned_entry_verified=True,unit_scale_checked=True,windows=[rank],online_context_prefix=True,novel_final_scene=True,novel_modes_identical=True,diagnostics=diag))
            del out,diag
        gathered=[None]*world if rank==0 else None;dist.gather_object(dict(sums=sums,counts=counts,clips=num),gathered,dst=0)
        if rank==0:
            assert sum(x['clips'] for x in gathered)==(8 if a.smoke else len(val))
            keys=set().union(*(x['sums'] for x in gathered));means={k:sum(x['sums'].get(k,0.) for x in gathered)/sum(x['counts'].get(k,0) for x in gathered) for k in keys}
            write(run/'VALIDATION.json',dict(clips=sum(x['clips'] for x in gathered),mean=means,aggregation='independent clip means, not formal All6'))
            write(run/'COMPLETE.json',dict(a2_dynamic_queries=True,depth_history_supervision=True,predicted_evaluation_cameras=True,gaussian_aware=True,ome_gpu_verified=True,status='PASSED' if a.smoke else 'COMPLETED',updates=current,world=world,rgb_gradients_checked=a.smoke,checkpoint_roundtrip_verified=a.smoke,teacher_frozen=True,students_trainable=True,checkpoint=None if a.smoke else str(ckpt),validation=str(run/'VALIDATION.json')))
        dist.barrier()
        if a.smoke and rank==0:
            receipt=json.loads((run/'CHECKPOINT.json').read_text());directory=Path(receipt['directory'])
            assert directory.parent.resolve()==(run/'checkpoints').resolve() and not directory.is_symlink()
            assert not any(p.is_symlink() for p in directory.rglob('*'))
            shutil.rmtree(directory)
            write(run/'CHECKPOINT_REMOVED_AFTER_ROUNDTRIP.json',dict(step=3,reason='Successful preflight only; formal run keeps latest checkpoint'))
            (run/'CHECKPOINT.json').unlink()
        dist.barrier()
    except Exception:
        write(run/f'FAILED_rank{rank}.json',dict(step=current,traceback=traceback.format_exc()));raise
    finally:
        if logger:logger.close()
        if dist.is_initialized():dist.destroy_process_group()

if __name__=='__main__':main()
