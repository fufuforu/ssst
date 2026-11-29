"""The actual joint worker must bootstrap A2 before understanding imports."""
import ast,json,time,types,unittest,tempfile
from pathlib import Path


class JointStartup(unittest.TestCase):
    def test_worker_reaches_a2_loader_before_understanding_imports(self):
        source=Path(__file__).resolve().parents[1]/'screen/joint.py'
        tree=ast.parse(source.read_text());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        events=[]
        class ReachedBootstrap(Exception):pass
        def load_a2():events.append('load_a2');raise ReachedBootstrap
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'reports').mkdir();(root/'reports/SELECTION.json').write_text('{"candidate":"b2"}')
            namespace=dict(ROOT=root,os=types.SimpleNamespace(environ={'LOCAL_RANK':'0','WORLD_SIZE':'8'}),json=json,time=time,datetime=__import__('datetime'),
                torch=types.SimpleNamespace(cuda=types.SimpleNamespace(set_device=lambda r:None),set_num_threads=lambda n:None),
                dist=types.SimpleNamespace(init_process_group=lambda *a,**k:events.append('dist')),
                load_a2=load_a2,write=lambda *a:None,traceback=__import__('traceback'))
            exec(compile(ast.Module(body=[run],type_ignores=[]),str(source),'exec'),namespace)
            with self.assertRaises(ReachedBootstrap):namespace['run']()
            self.assertEqual(events,['dist','load_a2'])


if __name__=='__main__':unittest.main()
