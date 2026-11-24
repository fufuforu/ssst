"""Exercise the real model-construction prelude without loading CUDA or weights."""
import ast,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from sprecon.budget_variant import repair_exporter_import_order,exporter

ROOT=Path(__file__).resolve().parents[1]

class ExportPrelude(unittest.TestCase):
    def prelude(self,text,tokens,children):
        fn=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='main')
        stop=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='target' for t in n.targets))
        fn=ast.FunctionDef(name='main',args=fn.args,body=fn.body[:stop],decorator_list=[])
        module=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
        events=[];cfg={'physical_render':{'units_per_meter':.15},'code_sha':'frozen','camera_protocol':'original','token_count':tokens,'children_per_token':children,'num_gaussians':65536}
        saved={'progress':dict(epoch=4,update_in_epoch=0,full_updates=4172),'meta':dict(code_sha='frozen',camera_protocol='original',config={})}
        def options(**kwargs):return SimpleNamespace(**kwargs)
        def model(*args,**kwargs):
            self.assertEqual(kwargs['native_options'],(tokens,children));events.append('construct');return SimpleNamespace(to=lambda device:object())
        # Stub the IMPORTED helper while executing the actual function body.
        import sprecon.budget_variant as budget
        oldopt,oldinstall=budget.native_options,budget.install
        budget.native_options=lambda c:(c['token_count'],c['children_per_token'])
        budget.install=lambda m,c:events.append('install')
        try:
            with tempfile.TemporaryDirectory() as folder:
                p=Path(folder);(p/'train').mkdir();(p/'train/TRAINING_COMPLETE.json').write_text(json.dumps({'full_updates':4172}))
                env=dict(Path=Path,sys=SimpleNamespace(argv=['export',str(p),str(p/'evaluation')]),load_run_config=lambda _:cfg,verify_job_snapshot=lambda _:None,
                         os=SimpleNamespace(environ=dict(RANK='0',LOCAL_RANK='0',WORLD_SIZE='4')),json=json,
                         torch=SimpleNamespace(cuda=SimpleNamespace(set_device=lambda _:None),device=lambda *args:'cuda',load=lambda *args,**kwargs:saved,backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),cudnn=SimpleNamespace(allow_tf32=True))),
                         dist=SimpleNamespace(init_process_group=lambda _:None),PROTOCOL='original',config_defaults={'train_siu3r_unified_query_v1':SimpleNamespace(evolve=options)},AnchorQPUnposedGT=model,UnifiedQueryConfig=options)
                exec(compile(module,'real_export_constructor','exec'),env);env['main']()
        finally:budget.native_options,budget.install=oldopt,oldinstall
        self.assertEqual(events,['construct','install'])
    def test_original_failure_is_reproduced_and_both_budgets_fixed(self):
        for arm,t,k in [('A1',2048,32),('A2',4096,16)]:
            text=(ROOT/f'experiments/stage_a_20261123_v1/{arm}/siu3r_protocol/export_original.py').read_text()
            with self.assertRaises(UnboundLocalError):self.prelude(text,t,k)
            fixed=repair_exporter_import_order(text)
            self.prelude(fixed,t,k)
            self.assertEqual(repair_exporter_import_order(fixed),fixed)
            # Only statement order changes, including no changes to render loop.
            before=ast.parse(text);after=ast.parse(fixed)
            b=next(n for n in before.body if isinstance(n,ast.FunctionDef) and n.name=='main')
            a=next(n for n in after.body if isinstance(n,ast.FunctionDef) and n.name=='main')
            self.assertCountEqual([ast.dump(n) for n in b.body],[ast.dump(n) for n in a.body])
    def test_future_budget_export_generation_is_fixed(self):
        p=ROOT/'experiments/superpoint_surface_components_20261122_v2/siu3r_protocol/export_original.py'
        text=exporter(p.read_text());self.prelude(text,2048,32)

if __name__=='__main__':unittest.main()
