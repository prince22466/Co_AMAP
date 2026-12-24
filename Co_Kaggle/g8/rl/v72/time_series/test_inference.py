import unittest,numpy as np
from inference import FrozenArrivalPredictor,causal_features
class TestInference(unittest.TestCase):
    def test_hash_and_probabilities(self):
        p=FrozenArrivalPredictor();X=np.zeros((12,2,43),np.float32);G=np.zeros((12,18),np.float32);s=np.zeros((12,2),np.float32);a=p.predict_latest(X,G,s);self.assertTrue(a['supported']);self.assertEqual(len(a['probabilities']),3)
        for x in a['probabilities'].values():self.assertEqual(x.shape,(2,12));self.assertTrue(np.all(np.diff(x,axis=1)>=0));self.assertTrue(np.all((x>=0)&(x<=1)))
        self.assertFalse(p.predict_latest(X[:11],G[:11],s[:11])['supported'])
    def test_permutation(self):
        p=FrozenArrivalPredictor();g=np.random.default_rng(42);X=g.normal(size=(30,4,43)).astype('float32');G=g.normal(size=(30,18)).astype('float32');s=np.zeros((30,2),np.float32);order=[3,0,2,1];a=p.predict_latest(X,G,s)['probabilities'];b=p.predict_latest(X[:,order],G,s)['probabilities']
        for k in a:np.testing.assert_allclose(a[k][order],b[k],atol=2e-6)
if __name__=='__main__':unittest.main()
