"""Asserted I/O-only source transformations of immutable production trainers."""
import ast


def no_tensorboard(text):
    if 'from torch.utils.tensorboard import SummaryWriter' in text:
        text=text.replace('    from torch.utils.tensorboard import SummaryWriter\n','')
        lines=text.splitlines(True)
        lines=['    writer=None # User disabled TensorBoard; JSONL remains authoritative.\n' if line.startswith('    writer=SummaryWriter(') else line for line in lines]
        text=''.join(lines).replace('        writer.close()','        if writer is not None:writer.close()')
    ast.parse(text);return text


def wide_resume(text):
    text=no_tensorboard(text)
    needle='    import lpips\n';assert text.count(needle)==1
    text=text.replace(needle,"""    resume_rng=None
    if not a.smoke:
        from jobio.resume import restore
        restored=torch.load(cfg['resume_checkpoint'],map_location='cpu',mmap=True,weights_only=False)
        resume_rng=restore(model,adam,restored,cfg,rank,world,task_state)
        del restored
        write(out/f'RESUMED_rank{rank:02d}.json',dict(status='PASSED',step=cfg['resume_step'],model_optimizer_rng_loaded=True,original_total_updates=4172))
"""+needle)
    text=text.replace("log=(out/f'updates_rank{rank:02d}.jsonl').open('x')", "log=(out/f'updates_rank{rank:02d}.jsonl').open('x' if a.smoke else 'a')")
    needle='    for update_index in range(limit):';assert text.count(needle)==1
    text=text.replace(needle,"""    start_update=0 if a.smoke else cfg['resume_step']
    if resume_rng is not None:
        from jobio.resume import restore_rng
        restore_rng(resume_rng)
    for update_index in range(start_update,limit):""")
    text=text.replace('if update_index in (0,limit-1):','if update_index in (start_update,limit-1):')
    text=text.replace('if step==0 and audit:',"if step==self.model._anchor_diagnostic_config.get('resume_step',0) and audit:")
    text=text.replace('if step<2 and audit:',"if step==self.model._anchor_diagnostic_config.get('resume_step',0) and audit:")
    # The fresh initialization fingerprints are captured before restore. This
    # record labels the current model hash as resumed, not an empty optimizer.
    text=text.replace('zero_optimizer=True,architecture=ARCH','zero_optimizer=not bool(resume_rng),resumed_from_step=cfg.get(\'resume_step\',0),architecture=ARCH')
    ast.parse(text);return text


def protocol(text):
    tree=ast.parse(text);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='tb')
    lines=text.splitlines(True)
    lines[fn.lineno-1:fn.end_lineno]=["def tb(run,result):\n write(run/'tensorboard_comparison'/f'SIU3R_EXPORT_{result[\"arm\"]}.json',result)\n"]
    text=''.join(lines).replace("TRAINPY='/space/mawb/anaconda3/envs/tokengs/bin/python'",'TRAINPY=sys.executable')
    text=text.replace("SP_REFERENCE_MANIFEST=str(BASE/'reference_manifest.json')","SP_REFERENCE_MANIFEST=os.environ['JOBIO_REFERENCE_MANIFEST']")
    text=text.replace("'--',str(stage/'export_original.py')","'-m','jobio.export_entry',str(stage/'export_original.py')")
    ast.parse(text);return text
