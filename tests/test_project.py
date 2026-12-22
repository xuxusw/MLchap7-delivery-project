import unittest
from src.project import features, generate, fit, predict

class ContractTests(unittest.TestCase):
    def test_late_event_rejected(self):
        r={'event_time':1,'arrival_time':3,'distance':100,'warehouse':.5,'rain':0}
        with self.assertRaises(ValueError): features(r,2)
        self.assertEqual(features(r,3),[100,.5,0])
    def test_invalid(self):
        r={'event_time':0,'arrival_time':0,'distance':100,'warehouse':.5,'rain':2}
        with self.assertRaises(ValueError): features(r,0)
    def test_seed_and_prediction(self):
        a=generate(100); self.assertEqual(a,generate(100))
        m=fit(a,'linear'); self.assertTrue(1<=predict(m,features(a[0],0))<=168)
    def test_future_event_does_not_change_past(self):
        r={'event_time':0,'arrival_time':0,'distance':100,'warehouse':.5,'rain':0}
        old=features(r,0); late={**r,'arrival_time':1}
        with self.assertRaises(ValueError): features(late,0)
        self.assertEqual(old,features(r,0))
if __name__=='__main__': unittest.main()
