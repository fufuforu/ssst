"""Exercise exported-frame selection and cumulative full-seg scoring without GPUs."""
import ast,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from stagea_next.transform import protocol
ROOT=Path(__file__).resolve().parents[1]
class ProtocolTests(unittest.TestCase):
    def source(self):return protocol((ROOT/'experiments/stage_a_export_recovery_20261124_v1/A2/siu3r_protocol/siu3r_protocol.py').read_text())
    def function(self,name,ns,text=None):
        fn=next(n for n in ast.parse(text or self.source()).body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'actual_stagea_next_protocol','exec'),ns);return ns[name]
    def test_rgb_subset_preserves_novel_segmentation_without_context_leakage(self):
        # One-window engineering fixture changes only the formal cohort-size assertion.
        source=self.source().replace('assert len(records)==1860','assert len(records)==1')
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);export=p/'siu3r';name='scene0000_00_context1_6';records=[dict(name=name,frame_ids=[1,6,2,3,4,5])]
            (export/'evaluation').mkdir(parents=True);(export/'evaluation/export_complete.json').write_text(json.dumps(dict(records=records)))
            for sub in ['rgb','rgb_gt','depth','depth_gt']:
                d=export/'evaluation/all'/name/sub;d.mkdir(parents=True)
                for f in range(1,7):(d/f'scene0000_00_{f}.png').write_bytes(b'fixture')
            output=export/'novel';seg=output/name/'target_seg_pred';seg.mkdir(parents=True);(seg/'pred.json').write_text('preserve independently recomputed Novel4 scores')
            ns=dict(read=lambda p:json.loads(Path(p).read_text()),os=__import__('os'))
            self.function('subset',ns,source)(export,output,'novel')
            self.assertEqual(sorted(x.name for x in (output/name/'rgb').iterdir()),[f'scene0000_00_{f}.png' for f in [2,3,4,5]])
            self.assertEqual((seg/'pred.json').read_text(),'preserve independently recomputed Novel4 scores')
    def test_score_uses_segmentation_for_novel_and_cumulative_epoch8(self):
        calls=[];writes={};pin='8ea80166be76854f938e90521f1a5b688b755c87';keys=('psnr','ssim','lpips','absrel','rmse')
        def read(p):
            p=str(p)
            if p.endswith('EXPORT_COMPLETE.json'):return dict(status='PASSED')
            if p.endswith('configuration.json'):return dict(cumulative_epochs=8)
            if p.endswith('FINAL_CHECKPOINT_FROZEN.json'):return dict(sha256='source-identical')
            metric={k:1. for k in keys}
            if p.endswith('novel_metrics.json'):metric.update({k:2. for k in ['context_miou','target_miou','context_pq','target_pq','context_map','target_map']})
            return dict(result=metric,official_evaluator_used=True,siu3r_commit=pin)
        ns=dict(read=read,PIN=pin,KEYS=keys,SCOREPY='scorepython',subprocess=SimpleNamespace(check_output=lambda a,**kw:(pin+'\n' if 'rev-parse' in a else ''),run=lambda a,**kw:calls.append(a)),subset=lambda *a:None,math=__import__('math'),write=lambda p,x:writes.update({Path(p).name:x}),tb=lambda *a:None)
        self.function('score',ns)(Path('/isolated'), 'B1')
        self.assertNotIn('--recon-only',calls[0]);self.assertIn('--recon-only',calls[1]);self.assertEqual(writes['RESULTS.json']['training_epochs'],8)
        self.assertIn('target_map',writes['RESULTS.json']['novel'])
if __name__=='__main__':unittest.main()
