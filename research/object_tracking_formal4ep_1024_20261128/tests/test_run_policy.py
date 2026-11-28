import unittest
from b2.run_policy import checkpoint_due,validation_due


class RunPolicy(unittest.TestCase):
    def test_final_only_never_saves_or_validates_at_intermediate_boundaries(self):
        for step in (25,100,396,500,792,1188,1583):
            self.assertFalse(checkpoint_due(step,1584,step%396==0,False,True))
            self.assertEqual(validation_due(step,1584,step%396==0,False,True,100),(False,False))
        self.assertTrue(checkpoint_due(1584,1584,True,False,True))
        self.assertEqual(validation_due(1584,1584,True,False,True,100),(False,True))

    def test_short_and_legacy_cadence_unchanged(self):
        self.assertTrue(checkpoint_due(128,128,True,True,False))
        self.assertEqual(validation_due(100,128,False,True,False,100),(False,False))
        self.assertTrue(checkpoint_due(25,1584,False,False,False))
        self.assertEqual(validation_due(100,1584,False,False,False,100),(True,False))
