import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

FIX=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(FIX))
from report_json import write_json

class ReportTests(unittest.TestCase):
    def test_nested_tensor_numeric_and_mask_roundtrip(self):
        with tempfile.TemporaryDirectory(dir=FIX/'tmp') as directory:
            p=Path(directory)/'report.json'
            value=dict(metrics=dict(mIoU=.4815492703473436),predicted_state=[dict(ids=torch.tensor([0,8,-1]),kept=torch.tensor([True,False,False]),aux=np.array([.25,.5]),score=np.float32(.75))])
            write_json(p,value);out=json.loads(p.read_text())
            self.assertEqual(out['metrics'],value['metrics']);self.assertEqual(out['predicted_state'][0]['ids'],[0,8,-1])
            self.assertEqual(out['predicted_state'][0]['kept'],[True,False,False]);self.assertEqual(out['predicted_state'][0]['aux'],[.25,.5])
    def test_nonfinite_does_not_overwrite_valid_result(self):
        with tempfile.TemporaryDirectory(dir=FIX/'tmp') as directory:
            p=Path(directory)/'report.json';write_json(p,dict(score=.5));before=p.read_bytes()
            with self.assertRaises(ValueError):write_json(p,dict(score=torch.tensor(float('nan'))))
            self.assertEqual(before,p.read_bytes())
    def test_unknown_objects_are_not_silently_stringified(self):
        with tempfile.TemporaryDirectory(dir=FIX/'tmp') as directory:
            p=Path(directory)/'report.json'
            with self.assertRaises(TypeError):write_json(p,dict(value=object()))
            self.assertFalse(p.exists())
    def test_actual_evaluator_writes_and_reloads_report(self):
        # Run the full report collector, metrics aggregation and atomic writer
        # with CPU structural fixtures. No weights, GPUs or live jobs are used.
        spec=importlib.util.spec_from_file_location('report_eval_under_test',FIX/'persistent_evaluate_fixed.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        import data_adapter,rgb_metrics,local_perceptual
        class Model:
            def __init__(self):
                self.c=SimpleNamespace(id_slots=8);self.identity=SimpleNamespace(threshold=.2);self.objects=SimpleNamespace(persistent_state=None);self.time=0
            def reset(self):self.time=0
            def eval(self):return self
            def step(self,image):
                self.time+=1
                cls=torch.full((1,1,4,21),-10.);cls[0,0,0,2]=10;cls[0,0,1,20]=10;cls[0,0,2,0]=10;cls[0,0,3,1]=10
                masks=torch.zeros(1,1,4,2,2);masks[:,:,0]=1
                lp=torch.full((1,4,9),-1e4);lp[0,0,0]=0
                return dict(class_logits=cls,id_logits=lp,global_ids=torch.tensor([0,-1,-1,-1]),query_support=[dict(stuff_indices=(2,3))],query_valid=torch.ones(1,1,4,dtype=torch.bool),local_prediction=dict(kept=torch.tensor([True,False,False,False])),local_render=dict(masks=masks,alpha=torch.ones(1,1,1,2,2)))
        class Scorer:
            def __init__(self,*args):pass
            def frame(self,*args):return {k:.5 for k in ('psnr','ssim','png_fixed1_psnr','png_fixed1_ssim','png_original_default_psnr','png_original_default_ssim')}
        sample=dict(RGB=torch.zeros(6,3,2,2),GT_sem=np.full((6,2,2),3),GT_ins=np.ones((6,2,2),dtype=np.int64),context_positions=[0,1],novel_positions=[2,3,4,5],row=dict(scan='structural_fixture',target_ids=list(range(6))))
        original_as_tensor=torch.as_tensor
        def cpu_tensor(*args,**kwargs):kwargs.pop('device',None);return original_as_tensor(*args,**kwargs)
        with tempfile.TemporaryDirectory(dir=FIX/'tmp') as directory:
            root=Path(directory);(root/'evaluation').mkdir()
            (root/'evaluation/evaluate.py').write_text('''import torch,numpy as np\ndef render_sample(model,sample,device):\n for j in sample['context_positions']:model.step(sample['RGB'][j:j+1])\n out=dict(rgb=sample['RGB'],semantic=sample['GT_sem'],instance=sample['GT_ins'],void={})\n return {'online':out,'final_scene':out},{'fixture':1}\n''')
            with patch.object(data_adapter,'read_sample',return_value=sample),patch.object(rgb_metrics,'RGBScorer',Scorer),patch.object(local_perceptual,'load_local_lpips',return_value=lambda a,b:torch.zeros(6,1,1,1)),patch.object(torch.Tensor,'cuda',lambda self,*args,**kwargs:self),patch.object(torch,'as_tensor',side_effect=cpu_tensor):
                for variant in ('P0','P1a','P1b','P2a','P2b'):
                    model=Model();module.evaluate(model,root,variant,0,[7],'fixture')
                    p=root/'evaluation'/(variant+'_step000_fixture.json');out=json.loads(p.read_text())
                    self.assertEqual(out['status'],'COMPLETED');self.assertEqual(out['windows'],1)
                    self.assertEqual(out['reports'][0]['predicted_state'][0]['ids'],[0,-1,-1,-1])
                    self.assertEqual(out['reports'][0]['predicted_state'][0]['kept'],[True,False,False,False])
                    self.assertEqual(out['by_rendering_mode']['online']['all_target6']['mIoU'],1.)
                    self.assertEqual(module.evaluate(model,root,variant,0,[7],'fixture'),out)

if __name__=='__main__':unittest.main()
