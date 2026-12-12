import unittest
import torch
from id_competition import resolve
from streamid.rendering import assemble,context_mask_nms

def legacy(masks,alpha,p,thing,eligible,scores,proposal,confidence):
    eligible=eligible.clone();proposal=proposal.clone();binary=masks[0]>=.5
    local=assemble(masks,alpha,p,thing,(3,4),eligible);candidates=local['kept'];classes=p.argmax(-1)
    for word in proposal[candidates&(proposal>=0)].unique().tolist():
        group=(candidates&(proposal==word)).nonzero().flatten()
        if len(group)<2:continue
        winner=int(group[(scores[group]*confidence[group].clamp_min(1e-6)).argmax()])
        for q in group.tolist():
            if q==winner:continue
            iou=(binary[q]&binary[winner]).sum()/(binary[q]|binary[winner]).sum().clamp_min(1)
            if int(classes[q])==int(classes[winner]) and float(iou)>=.3:eligible[q]=False
            else:proposal[q]=-1
    return assemble(masks,alpha,p,thing,(3,4),eligible),eligible,proposal

class IDConvergenceTests(unittest.TestCase):
    def fixture(self):
        p=torch.zeros(5,21);p[:3,2]=1;p[3,0]=1;p[4,1]=1
        masks=torch.zeros(1,5,1,8)
        masks[0,0,0,:4]=.95;masks[0,1,0,2:6]=.9;masks[0,2,0,3:7]=.85
        return masks,torch.ones(1,1,1,8),p,torch.tensor([True,True,True,False,False]),torch.tensor([7,7,7,-1,-1]),torch.ones(5)
    def test_suppression_reveals_a_second_claimant(self):
        masks,alpha,p,thing,proposal,confidence=self.fixture()
        eligible,scores=context_mask_nms(p,masks[0],alpha[0,0],thing)
        old,_,op=legacy(masks,alpha,p,thing,eligible,scores,proposal,confidence)
        self.assertEqual(op[old['kept']].tolist(),[7,7])
        new,_,np,_,splits,rounds=resolve(masks,alpha,p,thing,(3,4),eligible,scores,proposal,confidence)
        self.assertEqual(np[new['kept']].tolist(),[7,-1]);self.assertEqual(rounds,2);self.assertEqual(splits,1)
    def test_preserves_previously_successful_assignments(self):
        g=torch.Generator().manual_seed(20261212);successes=0
        for _ in range(200):
            masks,alpha,p,thing,proposal,confidence=self.fixture();masks[:,:3]=torch.rand((1,3,1,8),generator=g)
            eligible,scores=context_mask_nms(p,masks[0],alpha[0,0],thing)
            old,oe,op=legacy(masks,alpha,p,thing,eligible,scores,proposal,confidence)
            new,ne,np,_,_,rounds=resolve(masks,alpha,p,thing,(3,4),eligible,scores,proposal,confidence)
            words=np[new['kept']];words=words[words>=0]
            self.assertEqual(words.unique().numel(),words.numel());self.assertLessEqual(rounds,len(proposal))
            oldwords=op[old['kept']];oldwords=oldwords[oldwords>=0]
            if oldwords.unique().numel()==oldwords.numel():
                successes+=1
                for k in ('semantic','instance','kept'):self.assertTrue(torch.equal(old[k],new[k]))
                self.assertTrue(torch.equal(oe,ne));self.assertTrue(torch.equal(op,np))
        self.assertGreater(successes,0)

if __name__=='__main__':unittest.main()
