"""Four-rank adaptation using the existing audited two-microbatch trainer policy."""
import ast
from stagea_next.transform import change

def trainer(text):
    text=change(text,'def forward(self,batch,step):','def forward(self,batch,step,audit=True):')
    # Audit each logical update once, before the DDP output wrapper.
    text=change(text,'        if step==0:', '        if step==0 and audit:',count=2)
    text=change(text,'        if step<2:', '        if step<2 and audit:')
    text=change(text,"assert world==8;torch.cuda.set_device(local);device=torch.device('cuda',local)","assert world==cfg['world_size']==4 and cfg['gradient_accumulation_steps']==2 and cfg['global_batch']==8;torch.cuda.set_device(local);device=torch.device('cuda',local)")
    text=change(text,"gate['world_size']==8", "gate['world_size']==world and gate['gradient_accumulation_steps']==2")
    text=change(text,"epochs=cfg['cumulative_epochs'],world_size=8,global_batch=8)","epochs=cfg['cumulative_epochs'],world_size=world,gradient_accumulation_steps=2,global_batch=8)")
    begin="        index=orders[step//1043][(step%1043)*8+rank];batch=build_batch(opt,windows[index],device)\n"
    end="        if update_index in (0,limit-1):\n            new_gradients="
    start=text.index(begin);stop=text.index(end,start)
    replacement="""        from scripts.factorial_accumulation import sample_indices,accumulate
        indices=sample_indices(orders[step//1043],step%1043,rank,world,2)
        index=indices[0]
        weights=dict(schedule(4171,4172),lr=1e-5) if cfg['continuation'] else schedule(step,4172)
        for group in adam.param_groups:group['lr']=1e-5 if cfg['continuation'] else weights['lr'] if group['family']=='reconstruction' else 1e-4*lr_factor('full',step,4172)
        def first_batch(batch):
            if a.smoke and step==0:
                from scripts.smoke_v4init_isolated import validate_batch_contract
                write(out/f'BATCH_CONTRACT_rank{rank:02d}.json',validate_batch_contract(batch,windows[index]))
                with model.context_inputs(batch['images_input'],batch['intrinsics_all'][:,:2]):
                    write(out/f'ONLINE_NATIVE_INPUT_rank{rank:02d}.json',verify_online_native_inputs(model,batch['images_input']))
        def release_graph():
            model.core.reconstruction.anchor_final=None;model.core.reconstruction.anchor_seed=None
        batches=(build_batch(opt,windows[i],device) for i in indices)
        metrics=accumulate(ddp,batches,step,2,first_batch=first_batch,after_backward=release_graph)
"""
    text=text[:start]+replacement+text[stop:]
    text=change(text,'        del loss,lr,lu,batch;torch.cuda.synchronize()','        torch.cuda.synchronize()')
    text=change(text,"source_index=index,seconds=time.monotonic()-tick", "source_index=index,source_indices=indices,gradient_accumulation_steps=2,seconds=time.monotonic()-tick")
    text=change(text,'hashes=[None]*8;','hashes=[None]*world;')
    text=change(text,"world_size=8,global_batch=8,full_updates=cfg['source_updates']+limit", "world_size=world,gradient_accumulation_steps=2,global_batch=8,full_updates=cfg['source_updates']+limit")
    ast.parse(text);return text

def pilot_gate(text):
    text=change(text,'for rank in range(8):','for rank in range(4):')
    text=change(text,"updates=32,ranks=8,mode=", "updates=32,ranks=4,gradient_accumulation_steps=2,mode=")
    ast.parse(text);return text
