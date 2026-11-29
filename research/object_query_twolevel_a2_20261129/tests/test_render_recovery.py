"""Test the real renderer class, loaded without unrelated A2 model imports."""
import ast,sys,unittest
from pathlib import Path
import torch
from torch import nn
from streaming_v1.rendering import A2Renderer,understanding_maps

ROOT=Path(__file__).resolve().parents[1]
A2=Path('/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/A2')
sys.path.insert(0,str(A2/'model_code'))
source=ROOT/'screen/model.py';tree=ast.parse(source.read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FeatureRenderer')
namespace=dict(A2Renderer=A2Renderer,understanding_maps=understanding_maps,torch=torch)
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
FeatureRenderer=namespace['FeatureRenderer']


class Native(nn.Module):
    def render_feature_channels(self,g,m,view,k):
        x=m.mean(1)[:,None,:,None,None].expand(1,1,-1,8,8)
        return dict(images_pred=x,alphas_pred=x.new_ones(1,1,1,8,8))


class RenderRecovery(unittest.TestCase):
    def inputs(self):
        raw=torch.randn(1,3,19,requires_grad=True);membership=torch.randn(1,5,5,requires_grad=True)
        pred=dict(gaussians=torch.randn(1,5,23),membership=membership.sigmoid(),p_class=raw.softmax(-1),
            active_mask=torch.ones(1,3,dtype=torch.bool),object_ids=torch.arange(3)[None])
        return pred,torch.eye(4)[None,None],torch.tensor([[[8.,8.,4.,4.]]]),raw,membership
    def test_exact_boundary_guard_preserves_real_gradients(self):
        renderer=FeatureRenderer(Native());renderer.verify_assembly=True
        pred,camera,k,raw,membership=self.inputs()
        value=renderer.render_scene(pred,camera,k,assemble=False)
        self.assertNotIn('panoptic_semantic',value);self.assertEqual(renderer.assembly_verified_calls,1)
        loss=value['region_mass'].square().mean()+value['semantic_scores'].square().mean()
        grads=torch.autograd.grad(loss,(raw,membership))
        self.assertTrue(all(torch.isfinite(g).all() and float(g.abs().sum())>0 for g in grads))
    def test_guard_rejects_mutation_of_continuous_loss_input(self):
        class Corrupting(FeatureRenderer):
            def assemble_prediction(self,pred,render):
                with torch.no_grad():render['semantic_scores'].add_(1)
                return render
        renderer=Corrupting(Native());renderer.verify_assembly=True
        pred,camera,k,_,_=self.inputs()
        with self.assertRaises(AssertionError):renderer.render_scene(pred,camera,k,assemble=False)
    def test_normal_training_policy_is_unchanged(self):
        renderer=FeatureRenderer(Native());pred,camera,k,_,_=self.inputs()
        self.assertFalse(renderer.verify_assembly);self.assertFalse(renderer.assemble_loss_views)
        a=renderer.render_scene(pred,camera,k,assemble=False);b=renderer.render_scene(pred,camera,k,assemble=True)
        self.assertNotIn('panoptic_semantic',a);self.assertIn('panoptic_semantic',b)
        for key in ['region_mass','semantic_scores']:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
