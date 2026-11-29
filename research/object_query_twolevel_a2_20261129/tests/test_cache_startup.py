"""Execute the real worker prefix in a clean dependency namespace, without GPU."""
import ast,sys,time,types,unittest
from pathlib import Path


class CacheStartup(unittest.TestCase):
    def test_native_dependency_imports_follow_a2_bootstrap(self):
        source=Path(__file__).resolve().parents[1]/'screen/cache.py'
        tree=ast.parse(source.read_text());work=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='work')
        names=['b2','b2.config','b2.data','native_scannet','native_scannet.core','lpips']
        saved={name:sys.modules.get(name) for name in names};events=[]
        class DependenciesReady(Exception):pass
        def module(name,**values):
            value=types.ModuleType(name);value.__dict__.update(values);sys.modules[name]=value;return value
        def load_a2():
            events.append('load_a2')
            module('native_scannet',__path__=[]);module('native_scannet.core',ssim_loss=object());module('lpips')
            return object(),{}
        def provider(model):events.append('provider');raise DependenciesReady
        try:
            for name in names:sys.modules.pop(name,None)
            module('b2',__path__=[]);module('b2.config',Config=object)
            module('b2.data',Dataset=object,move_batch=object,scopes=object)
            namespace=dict(ROOT=source.parents[1],time=time,load_a2=load_a2,Provider=provider,
                torch=types.SimpleNamespace(cuda=types.SimpleNamespace(set_device=lambda rank:events.append('cuda')),
                    set_num_threads=lambda count:events.append('threads')))
            exec(compile(ast.Module(body=[work],type_ignores=[]),str(source),'exec'),namespace)
            with self.assertRaises(DependenciesReady):namespace['work'](0,8)
            self.assertEqual(events,['cuda','threads','load_a2','provider'])
        finally:
            for name,value in saved.items():
                if value is None:sys.modules.pop(name,None)
                else:sys.modules[name]=value


if __name__=='__main__':unittest.main()
