"""Eight independent evaluation shards, exact original selected metrics."""
import gc,json
from pathlib import Path
import torch
import torch.distributed as dist
from common import ROOT,write
from evaluation_rng import rng_neutral

@rng_neutral
def evaluate_split(model,arm,step,split,indices):
    from persistent_evaluate import evaluate
    from selected_metrics import aggregate
    rank=dist.get_rank();world=dist.get_world_size();was_training=model.training
    model.eval();model.reset()
    try:
        report=evaluate(model,ROOT,arm,step,indices[rank::world],split+'_rank%d'%rank)
        dist.barrier()
        if rank==0:
            reports=[json.loads((ROOT/'evaluation'/f'{arm}_step{step:03d}_{split}_rank{r}.json').read_text()) for r in range(world)]
            rows=[row for item in reports for row in item['reports']]
            assert len(rows)==len(indices) and sorted(row['index'] for row in rows)==sorted(indices)
            rows.sort(key=lambda row:indices.index(row['index']))
            bymode={mode:aggregate([dict(scopes=row['modes'][mode]['scopes']) for row in rows]) for mode in ('online','final_scene')}
            write(ROOT/'evaluation'/f'{arm}_step{step:03d}_{split}.json',dict(status='COMPLETED',variant=arm,step=step,label=split,
                windows=len(rows),indices=indices,by_rendering_mode=bymode,reports=rows,aggregation='original frame/object weighted aggregation across all shards'))
        dist.barrier()
    finally:
        model.reset();model.train(was_training);gc.collect();torch.cuda.empty_cache()

@rng_neutral
def evaluate_long(model,arm,step):
    from persistent_diagnostics import StateDiagnostics
    from PIL import Image
    import numpy as np
    rank=dist.get_rank();world=dist.get_world_size();plan=json.loads((ROOT/'SEQUENCE_PLAN.json').read_text());rows=[];was_training=model.training
    try:
        for seq_index,seq in enumerate(plan['sequences']):
            for length in (4,8,16):
                if (seq_index*3+(4,8,16).index(length))%world!=rank:continue
                model.eval();model.reset();diag=StateDiagnostics();trace=[];scene=Path(seq['scene_root']);audit=json.loads(Path(seq['data_audit']).read_text())
                for frame in seq['frames'][:length]:
                    for rel in (f'color/{frame}.jpg',f'panoptic/{frame}.png'):
                        stat=(scene/rel).stat();expected=audit['files'][rel]
                        assert stat.st_size==expected['size'] and stat.st_mtime_ns==expected['mtime_ns']
                    with Image.open(scene/f'color/{frame}.jpg') as im:rgb=torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1).float()[None].cuda()/255
                    with torch.no_grad():out=model.step(rgb)
                    with Image.open(scene/f'panoptic/{frame}.png') as im:packed=np.asarray(im).astype(np.int64)
                    if packed.ndim==3:packed=packed[...,0]+256*packed[...,1]+65536*packed[...,2]
                    sem=torch.from_numpy(packed//1000-1).cuda();ins=torch.from_numpy(packed%1000).cuda();persistent=model.objects.persistent_state
                    diag.add(out,sem,ins,persistent.memory.states if persistent is not None else None)
                    trace.append(dict(frame=frame,IDs=out['global_ids'][out['local_prediction']['kept']].cpu().tolist(),state_count=len(model.memory.used)))
                    del out,rgb,sem,ins
                rows.append(dict(scan=seq['scan'],split=seq['split'],length=length,diagnostics=diag.result(),trace=trace));model.reset();gc.collect();torch.cuda.empty_cache()
        write(ROOT/'evaluation'/f'{arm}_step{step:03d}_sequences_rank{rank}.json',dict(reports=rows))
        dist.barrier()
        if rank==0:
            allrows=[row for r in range(world) for row in json.loads((ROOT/'evaluation'/f'{arm}_step{step:03d}_sequences_rank{r}.json').read_text())['reports']]
            assert len(allrows)==9
            write(ROOT/'evaluation'/f'{arm}_step{step:03d}_sequences.json',dict(status='COMPLETED',variant=arm,step=step,RGB_only=True,causal=True,reports=allrows))
        dist.barrier()
    finally:model.reset();model.train(was_training)
