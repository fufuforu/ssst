"""Adversarial CPU contracts against the running sealed model, no source edits."""
import copy,hashlib,inspect,json,sys,unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
SOURCE=Path('/space/mawb/persistent_object_semantic_commit_20261212_v4_retry1')
sys.path[:0]=[str(ROOT),str(SOURCE),str(SOURCE/'source'),str(SOURCE/'tests')]
from id_competition import resolve
from streamid.rendering import context_mask_nms
from streamid.persistent_state import observation_routes,PersistentObjectMemory
from streamid.persistent_supervision import SupervisionLedger,supervised_frame
from ugo_model import GuidedModel
import test_persistent_state as fixtures
from admission_checks import metric_admission

torch.set_num_threads(2)

class PipelineTests(unittest.TestCase):
    def test_fuzz_ID_convergence_1000_cases(self):
        g=torch.Generator().manual_seed(20261212)
        for case in range(1000):
            q=2+case%31;h=1+case%4;w=1+case%13
            p=torch.randn(q,21,generator=g).softmax(-1)
            p[:-2,:2]=0
            p[:,-1]*=.1;p=p/p.sum(-1,keepdim=True);p[-2:]=0;p[-2,0]=1;p[-1,1]=1
            regions=torch.rand(1,q,h,w,generator=g);alpha=torch.rand(1,1,h,w,generator=g)
            thing=torch.rand(q,generator=g)>.2;thing[-2:]=False
            if case%25==0:regions.zero_()
            if case%25==1:regions[:,:-2]=regions[:,:1]
            if case%25==2:p[:-2]=0;p[:-2,-1]=1
            if case%25==3:alpha.zero_()
            eligible,scores=context_mask_nms(p,regions[0],alpha[0,0],thing)
            proposal=torch.randint(-1,5,(q,),generator=g);proposal[-2:]=-1
            confidence=torch.rand(q,generator=g)
            out,eligible,words,_,_,rounds=resolve(regions,alpha,p,thing,(q-2,q-1),eligible,scores,proposal,confidence)
            kept=out['kept'];stable=words[kept];stable=stable[stable>=0]
            self.assertEqual(stable.unique().numel(),stable.numel());self.assertLessEqual(rounds,q)
            self.assertFalse(bool((kept&(~thing)).any()))

    def test_association_shapes_validity_confidence_and_no_fallback(self):
        g=torch.Generator().manual_seed(77)
        class Head:
            threshold=.5
            def __init__(self,pnew,old):self.pnew=pnew;self.old=old
            def associate(self,features,history,words):return dict(p_new=self.pnew,old_prob=self.old,words=words,log_probs=torch.zeros(len(features),17))
        for n in (0,1,7):
            for s in (0,1,4):
                features=torch.rand(n,8,generator=g);history=torch.rand(s,8,generator=g);words=torch.arange(s)
                old=torch.rand(n,s,generator=g)
                if s:old=old/old.sum(-1,keepdim=True).clamp_min(1e-9)
                pn=torch.rand(n,generator=g);valid=torch.rand(n,generator=g)>.3
                result=observation_routes(Head(pn,old),features,history,words,torch.full((n,),2),torch.rand(12,n,generator=g),valid)
                self.assertEqual(tuple(result['proposal'].shape),(n,))
                for q,col in enumerate(result['proposal'].tolist()):
                    if col<0:continue
                    self.assertTrue(bool(valid[q]));self.assertLessEqual(float(pn[q]),.5)
                    self.assertEqual(col,int(old[q].argmax()))
                    self.assertAlmostEqual(float(result['confidence'][q]),float((1-pn[q])*old[q,col]),places=6)

    def test_loss_GT_does_not_mutate_routing_inputs(self):
        c,sem,ins,sup,cls,masks,ledger=fixtures.Tests().fixture(variant='P1b')
        sup['proposed_ids']=torch.tensor([7,7,-1,-1,-1]);sup['history_queries']=torch.randn(1,16)
        original={k:v.clone() for k,v in sup.items() if torch.is_tensor(v)};before_cls=cls.clone();before_masks=masks.clone()
        supervised_frame(cls,masks,sem,ins,c,torch.ones(5,dtype=torch.bool),sup,ledger)
        for k,v in original.items():self.assertTrue(torch.equal(v,sup[k]),k)
        self.assertTrue(torch.equal(cls,before_cls));self.assertTrue(torch.equal(masks,before_masks))
        self.assertEqual(list(inspect.signature(GuidedModel.step).parameters),['self','image'])

    def test_unobserved_state_is_immutable_across_16_steps(self):
        m=PersistentObjectMemory();q=torch.randn(16);center=torch.zeros(3);p=torch.ones(21)/21
        m.commit(3,q,center,p,.8,0,True)
        for t in range(1,17):m.commit(3,torch.randn(16),torch.randn(3),p,.2,t,False)
        self.assertTrue(torch.equal(m.states[3].query,q));self.assertEqual(m.states[3].last_seen,0)

    def test_actual_manifest_hash_and_scene_separation(self):
        pin=json.loads((SOURCE/'DATA_PROTOCOL.json').read_text());data=Path(pin['manifest']).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),pin['sha256'])
        records=[r for r in json.loads(data)['records'] if r['split']=='train'];plan=json.loads((SOURCE/'PLAN.json').read_text())
        selected=[records[i] for i in plan['train']['dataset_positions']];self.assertEqual(len(selected),96)
        train={r['scene'].split('_')[0] for r in selected}
        pair=Path('/space/mawb/streamvggt_2view_a2causal_siu3r1860_eval_20261204_v1/protocol/val_pair.json')
        pairs=json.loads(pair.read_text());stage={pairs[i]['scan'].split('_')[0] for i in plan['validation']['indices']};holdout={pairs[i]['scan'].split('_')[0] for i in plan['independent_holdout']['indices']}
        self.assertEqual(len(plan['validation']['indices']),48);self.assertEqual(len(plan['independent_holdout']['indices']),12)
        self.assertFalse(train&holdout);self.assertFalse(stage&holdout)
        for row in selected:self.assertFalse(set(row['context'])&set(row['target']))

    def test_admission_blocks_joint_regression_and_never_accepts_missing_data(self):
        policy=json.loads((ROOT/'ADMISSION_POLICY.json').read_text())
        base=dict(status='COMPLETED',step=0,windows=48,indices=[1],by_rendering_mode=dict(final_scene=dict(all_target6=dict(mIoU=.45,T_mIoU=.36,T_SR=.8))),reports=[dict(identity=dict(counts=dict(GT_visible=100,recalled50=60,duplicate_commits=0)))])
        candidate=copy.deepcopy(base);candidate['step']=100
        self.assertTrue(metric_admission(policy,base,candidate)['admitted'])
        candidate['by_rendering_mode']['final_scene']['all_target6'].update(mIoU=.44,T_mIoU=.35)
        self.assertFalse(metric_admission(policy,base,candidate)['admitted'])
        candidate=copy.deepcopy(base);candidate['step']=100;candidate['reports'][0]['identity']['counts']['recalled50']=50
        self.assertFalse(metric_admission(policy,base,candidate)['admitted'])
        candidate['windows']=47
        with self.assertRaises(ValueError):metric_admission(policy,base,candidate)

if __name__=='__main__':unittest.main()
