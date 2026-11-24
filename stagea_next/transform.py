"""Small, asserted adaptations of the completed Stage A trainer/exporter."""
import ast

def change(text,old,new,count=1):
    assert text.count(old)==count,(old,text.count(old));return text.replace(old,new)

def trainer(text):
    text=change(text,'from native_scannet.core import schedule','from native_scannet.core import schedule\nfrom stagea_next.runtime import initialize_training')
    text=change(text,'step=step,understanding_weight=min(1.,(step+1)/1043)',"step=step+self.model._anchor_diagnostic_config['source_updates'],understanding_weight=1. if self.model._anchor_diagnostic_config['continuation'] else min(1.,(step+1)/1043)")
    old="ARCH=cfg['architecture'];model=AnchorQPUnposedGT(opt,config=config,scene_scale_head=False,adaptation_config=cfg,native_options=native_options(cfg)).to(device)\n    proof=initialize_adapted_zero(model,saved,cfg);del saved\n    install(model,cfg)"
    text=change(text,old,"ARCH=cfg['architecture'];model,proof=initialize_training(opt,saved,cfg,device);config=model.config;del saved")
    text=change(text,'epochs=4,world_size=8,global_batch=8)',"epochs=cfg['cumulative_epochs'],world_size=8,global_batch=8)")
    text=change(text,'        if step<2:',"        if step==0:\n            from stagea_next.runtime import audit_understanding\n            audit_understanding(self.model,output['prediction'])\n        if step<2:")
    text=change(text,'range(4)]',"range(cfg['source_epochs'],cfg['source_epochs']+4)]")
    text=change(text,"weights=schedule(step,4172)\n        for group in adam.param_groups:group['lr']=weights['lr'] if group['family']=='reconstruction' else 1e-4*lr_factor('full',step,4172)","weights=dict(schedule(4171,4172),lr=1e-5) if cfg['continuation'] else schedule(step,4172)\n        for group in adam.param_groups:group['lr']=1e-5 if cfg['continuation'] else weights['lr'] if group['family']=='reconstruction' else 1e-4*lr_factor('full',step,4172)")
    text=change(text,"understanding_weight=min(1.,(step+1)/1043),peak_allocated_bytes", "understanding_weight=1. if cfg['continuation'] else min(1.,(step+1)/1043),peak_allocated_bytes")
    text=change(text,"writer.add_scalar('lr/understanding',1e-4*lr_factor('full',step,4172),step+1)","writer.add_scalar('lr/understanding',1e-5 if cfg['continuation'] else 1e-4*lr_factor('full',step,4172),cfg['source_updates']+step+1)")
    text=change(text,"writer.add_scalar('train/'+k,v,step+1)","writer.add_scalar('train/'+k,v,cfg['source_updates']+step+1)")
    text=change(text,"writer.add_scalar('lr/native',weights['lr'],step+1)","writer.add_scalar('lr/native',weights['lr'],cfg['source_updates']+step+1)")
    text=change(text,"progress=dict(epoch=(step+1)//1043,update_in_epoch=(step+1)%1043,full_updates=step+1)","progress=dict(epoch=(cfg['source_updates']+step+1)//1043,update_in_epoch=(step+1)%1043,full_updates=cfg['source_updates']+step+1)")
    text=change(text,'world_size=8,global_batch=8,full_updates=limit,',"world_size=8,global_batch=8,full_updates=cfg['source_updates']+limit,")
    text=change(text,'progress=dict(epoch=0 if a.smoke else 4,update_in_epoch=limit if a.smoke else 0,full_updates=limit)',"progress=dict(epoch=cfg['source_epochs'] if a.smoke else cfg['cumulative_epochs'],update_in_epoch=limit if a.smoke else 0,full_updates=cfg['source_updates']+limit)")
    # Recipe metadata reflects the actual optimizer from its creation.
    text=change(text,"weight_decay=wd,lr=1e-4,family=family)","weight_decay=wd,lr=1e-5 if cfg['continuation'] else 1e-4,family=family)")
    text=change(text,'optimizer_class=torch.optim.AdamW,lr=1e-4,','optimizer_class=torch.optim.AdamW,lr=1e-5 if cfg[\'continuation\'] else 1e-4,')
    text=change(text,'metrics.update(update=step+1,epoch=step//1043,','metrics.update(update=step+1,epoch=cfg[\'source_epochs\']+step//1043,')
    ast.parse(text);return text

def exporter(text):
    text=change(text,'from sprecon.budget_variant import install as install_sp, native_options\n','from stagea_next.runtime import make_eval_model\n')
    text=change(text,"model=AnchorQPUnposedGT(opt,config=UnifiedQueryConfig(**saved['meta']['config']),scene_scale_head=False,adaptation_config=cfg,native_options=native_options(cfg)).to(device)\n    install_sp(model,cfg)","model=make_eval_model(opt,UnifiedQueryConfig(**saved['meta']['config']),cfg,device)")
    text=change(text,"['full_updates']==4172","['full_updates']==cfg['cumulative_updates']")
    text=change(text,'dict(epoch=4,update_in_epoch=0,full_updates=4172)',"dict(epoch=cfg['cumulative_epochs'],update_in_epoch=0,full_updates=cfg['cumulative_updates'])")
    text=change(text,"write_official_pair(_official_export_view(render),batch,w,root/'all',target_frames='all');pair=root/'all'/name", "write_official_pair(_official_export_view(render),batch,w,root/'all',target_frames='all')\n            write_official_pair(_official_export_view(render),batch,w,root.parent/'novel',target_frames='novel');pair=root/'all'/name")
    ast.parse(text);return text

def protocol(text):
    text=change(text,'from scripts.instok_adapt_pipeline import validate','from stagea_next.runtime import validate_completion as validate')
    text=change(text,"output.mkdir(exist_ok=False)","output.mkdir(exist_ok=(split=='novel'))")
    text=change(text,"dest=output/name/sub;dest.mkdir(parents=True)","dest=output/name/sub;dest.mkdir(parents=True,exist_ok=True)")
    # Novel segmentation is exported directly using only Novel4 for pred.json
    # scores; context directory retains just the two Context frames.
    text=change(text,"result=dict(status='PASSED',arm=arm,official_evaluator_used=True,siu3r_commit=PIN,windows=1860,training_epochs=4,reused_historical_results=False)","result=dict(status='PASSED',arm=arm,official_evaluator_used=True,siu3r_commit=PIN,windows=1860,training_epochs=read(run/arm/'configuration.json')['cumulative_epochs'],reused_historical_results=False)")
    text=change(text,"'--recon-only','--device','cuda:0'", "*(['--recon-only'] if split=='context' else []),'--device','cuda:0'")
    ast.parse(text);return text
