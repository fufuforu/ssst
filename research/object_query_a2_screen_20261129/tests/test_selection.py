import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import screen.select as selection


class Selection(unittest.TestCase):
    def test_shared_heads_and_uncertainty_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'reports').mkdir()
            for variant,value in [('b2',.2),('v3',.3),('v4',.4)]:
                for seed in [42,43]:
                    out=root/'runs'/f'{variant}_seed{seed}';out.mkdir(parents=True)
                    (out/'COMPLETE.json').write_text(json.dumps(dict(status='PASSED',updates=128)))
                    (out/'INITIALIZATION.json').write_text(json.dumps(dict(common_heads_sha256=str(seed))))
                    (out/'updates.jsonl').write_text(''.join(json.dumps(dict(seconds=1.))+'\n' for _ in range(128)))
                    quality=dict(panoptic_PQ=value,AP50=.2,semantic_mIoU=.5)
                    result=dict(novel=quality,current=quality,streaming=dict(identity_checks=10,id_switches=0,
                        discovery_pred=10,discovery_gt=10,discovery_tp=8,duplicate_births=1,object_coverage=.8),
                        scenes=[dict(scene=f'scene{i}',scores=dict(novel=quality)) for i in range(24)])
                    (out/'validation_128.json').write_text(json.dumps(result))
            with patch.object(selection,'ROOT',root):
                result=selection.choose();self.assertEqual(result['candidate'],'v4');self.assertTrue(result['quality_ranking_confident'])
                path=root/'runs/v4_seed43/validation_128.json';value=json.loads(path.read_text());value['novel']['panoptic_PQ']=.19
                # These dictionaries are independent after JSON deserialization.
                for item in value['scenes']:item['scores']['novel']['panoptic_PQ']=.19
                path.write_text(json.dumps(value));result=selection.choose()
                self.assertFalse(result['quality_ranking_confident'])
                path=root/'runs/v4_seed43/INITIALIZATION.json';path.write_text(json.dumps(dict(common_heads_sha256='different')))
                with self.assertRaises(AssertionError):selection.choose()


if __name__=='__main__':unittest.main()
