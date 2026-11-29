import ast,unittest,types
from pathlib import Path
from contextlib import contextmanager
import torch

source=Path(__file__).resolve().parents[1]/'screen/inference_diagnostic.py'
tree=ast.parse(source.read_text());names={'difference','replay_native_seed'}
namespace=dict(torch=torch,contextmanager=contextmanager)
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(source),'exec'),namespace)
difference=namespace['difference'];replay_native_seed=namespace['replay_native_seed']


class Diagnostic(unittest.TestCase):
    def test_original_precision_error_is_not_relabeled_as_pass(self):
        result=difference(torch.tensor([1.+.015625]),torch.tensor([1.]))
        self.assertFalse(result['strict_close']);self.assertEqual(result['max_abs'],.015625)
    def test_discrete_identity_requires_exact_equality(self):
        self.assertFalse(difference(torch.tensor([1,2]),torch.tensor([1,3]))['strict_close'])
        self.assertTrue(difference(torch.tensor([1,2]),torch.tensor([1,2]))['strict_close'])
    def test_input_replay_is_scoped_and_restored_after_failure(self):
        original=lambda cloud,seed:'live'
        initializer=types.SimpleNamespace(forward=original)
        model=types.SimpleNamespace(reconstruction=types.SimpleNamespace(decoder=types.SimpleNamespace(native=types.SimpleNamespace(sp_initializer=initializer))))
        cloud={};seed={'fixed':True};frames=[{'native_observation':{'cloud':cloud,'seed':seed}}]
        with self.assertRaises(RuntimeError):
            with replay_native_seed(model,frames):
                self.assertIs(initializer.forward(cloud,{}),seed)
                raise RuntimeError('probe')
        self.assertIs(initializer.forward,original)


if __name__=='__main__':unittest.main()
