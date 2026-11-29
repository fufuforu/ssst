import unittest,types
import torch
from torch import nn
from screen.parity_fixture import SharedObservations


class ParityFixture(unittest.TestCase):
    def test_shared_inputs_replay_outputs_and_restore_module(self):
        module=nn.Linear(2,2);x=torch.ones(1,2)
        original=module.forward
        with torch.no_grad():
            with SharedObservations([('sp',module,'forward',False)]) as fixture:
                a=module(x);fixture.replay();b=module(x)
                torch.testing.assert_close(a,b,rtol=0,atol=0)
                self.assertEqual(fixture.report()['replayed_calls'],1)
        self.assertNotIn('forward',vars(module));self.assertEqual(module.forward,original)
    def test_different_inputs_fail_even_with_same_shape(self):
        module=nn.Linear(2,2)
        with torch.no_grad(),self.assertRaisesRegex(AssertionError,'values'):
            with SharedObservations([('sp',module,'forward',False)]) as fixture:
                module(torch.ones(1,2));fixture.replay();module(torch.zeros(1,2))
        self.assertNotIn('forward',vars(module))
    def test_missing_calls_fail_and_restore(self):
        module=nn.Linear(2,2)
        with torch.no_grad(),self.assertRaisesRegex(AssertionError,'Missing'):
            with SharedObservations([('sp',module,'forward',False)]) as fixture:
                module(torch.ones(1,2));fixture.replay()
        self.assertNotIn('forward',vars(module))
    def test_different_call_order_fails(self):
        a=nn.Linear(2,2);b=nn.Linear(2,2);x=torch.ones(1,2)
        with torch.no_grad(),self.assertRaisesRegex(AssertionError,'order'):
            with SharedObservations([('a',a,'forward',False),('b',b,'forward',False)]) as fixture:
                a(x);b(x);fixture.replay();b(x)
        self.assertNotIn('forward',vars(a));self.assertNotIn('forward',vars(b))
    def test_training_graph_cannot_use_fixture(self):
        with self.assertRaisesRegex(AssertionError,'forbidden'):
            with SharedObservations([]):pass
    def test_renderer_instance_native_identity_is_checked(self):
        class Lift:
            def __init__(self,native):self.native=native
            def lift(self,x):return x+1
        native=object();a=Lift(native);b=Lift(native);x=torch.ones(1)
        original=Lift.lift
        with torch.no_grad():
            with SharedObservations([('lift',Lift,'lift',True)]) as fixture:
                first=a.lift(x);fixture.replay();second=b.lift(x)
                torch.testing.assert_close(first,second,rtol=0,atol=0)
        self.assertIs(Lift.lift,original)
    def test_original_input_is_copied_before_mutation(self):
        module=nn.Linear(2,2);x=torch.ones(1,2)
        with torch.no_grad(),self.assertRaisesRegex(AssertionError,'values'):
            with SharedObservations([('sp',module,'forward',False)]) as fixture:
                module(x);fixture.replay();x.zero_();module(x)
        self.assertNotIn('forward',vars(module))


if __name__=='__main__':unittest.main()
