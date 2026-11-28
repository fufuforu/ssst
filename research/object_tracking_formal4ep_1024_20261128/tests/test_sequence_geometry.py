import unittest
import tempfile,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from construct_sequences import coverage,audit_scene


def planar_frame(x=0.,stride=4):
    k=np.array([[16.,0.,8.],[0.,16.,8.],[0.,0.,1.]])
    y,u=np.mgrid[0:16:stride,0:16:stride];z=np.ones_like(y,dtype=float)*2
    camera=np.eye(4);camera[0,3]=x
    local=np.stack(((u+.5-8)/16*z,(y+.5-8)/16*z,z),-1).reshape(-1,3)
    return dict(world=local+camera[:3,3],camera=camera,depth=np.ones((16,16))*2),k


class GeometryCoverage(unittest.TestCase):
    def test_same_view_has_full_overlap_and_no_new_surface(self):
        frame,k=planar_frame()
        self.assertEqual(coverage(frame,[frame],k,.1),1.)
        self.assertEqual(1-coverage(frame,[frame],k,.1),0.)

    def test_translation_produces_overlap_and_new_field(self):
        previous,k=planar_frame();current,_=planar_frame(.5)
        value=coverage(current,[previous],k,.1)
        self.assertGreater(value,.15);self.assertLess(value,.99)

    def test_union_coverage_does_not_count_hidden_surface(self):
        previous,k=planar_frame();current,_=planar_frame(.5)
        value=coverage(current,[previous],k,.1)
        self.assertGreaterEqual(coverage(current,[previous,current],k,.1),value)
        hidden=dict(previous,depth=np.ones((16,16)))
        self.assertEqual(coverage(current,[hidden],k,.1),0.)

    def test_static_sequence_is_kept_without_mandatory_novelty(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);scene=root/'train/static_scene'
            for folder in ['color','depth','panoptic','extrinsic']:(scene/folder).mkdir(parents=True)
            np.savetxt(scene/'intrinsic.txt',np.array([[128,0,128],[0,128,128],[0,0,1]]))
            for fid in range(21):
                Image.fromarray(np.zeros((256,256,3),np.uint8)).save(scene/'color'/f'{fid}.jpg')
                Image.fromarray(np.full((256,256),1000,np.uint16)).save(scene/'depth'/f'{fid}.png')
                Image.fromarray(np.full((256,256),3001,np.uint16)).save(scene/'panoptic'/f'{fid}.png')
                np.savetxt(scene/'extrinsic'/f'{fid}.txt',np.eye(4))
            policy=json.loads((Path(__file__).resolve().parents[1]/'sequence_policy.json').read_text())
            with patch('construct_sequences.SOURCE',root):
                result=audit_scene(('train','static_scene',[(0,dict(context=[3,9]))],policy,str(root/'audit')))
            self.assertEqual(len(result['records']),1)
            record=result['records'][0]
            self.assertEqual(record['context_novel_fraction'],[0.,0.,0.])
            self.assertTrue({3,9}<=set(record['context']))
            self.assertEqual(len(set(record['context']+record['target'])),7)
