import unittest,copy,math
from stagea_next.report import understanding_metrics
class ReportRepair(unittest.TestCase):
 def values(self):return dict(context_miou=.59,target_miou=.58,context_pq=.68,target_pq=.67,context_map={'map':.26,'map_50':.44,'map_per_class':[.1,.2]},target_map={'map':.25,'map_50':.43})
 def test_nested_ap_uses_map_not_ap50_and_keeps_input(self):
  raw=self.values();old=copy.deepcopy(raw);r=understanding_metrics(raw);self.assertEqual(r['context_map'],.26);self.assertEqual(r['target_map'],.25);self.assertEqual(raw,old)
 def test_scalar_ap_backward_compatible(self):
  raw=self.values();raw.update(context_map=.27,target_map=.26);self.assertEqual(understanding_metrics(raw)['context_map'],.27)
 def test_missing_map_or_nonfinite_is_rejected(self):
  raw=self.values();raw['context_map']={'map_50':.7}
  with self.assertRaises(KeyError):understanding_metrics(raw)
  raw=self.values();raw['target_miou']=float('nan')
  with self.assertRaises(ValueError):understanding_metrics(raw)
if __name__=='__main__':unittest.main()
