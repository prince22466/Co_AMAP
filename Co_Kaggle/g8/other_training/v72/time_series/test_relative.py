import unittest,numpy as np
from fit_relative import relative_features
class RelativeFeaturesTests(unittest.TestCase):
    def test_future_suffix_does_not_change_prefix(self):
        g=np.random.default_rng(42);e={'full':g.normal(size=(620,3,100)).astype('float32'),'base':g.normal(size=(620,3,18)).astype('float32')};e['full'][5,0,1]=np.nan;a=relative_features(e)['full'];f={k:v.copy() for k,v in e.items()};f['full'][400:]+=30.;f['base'][400:]-=20.;b=relative_features(f)['full'];np.testing.assert_array_equal(a[:400],b[:400]);self.assertFalse(np.array_equal(a[400:],b[400:],equal_nan=True))
    def test_room_order_permutation(self):
        g=np.random.default_rng(9);e={'full':g.normal(size=(305,5,100)).astype('float32'),'base':g.normal(size=(305,5,18)).astype('float32')};order=[4,2,1,0,3];a=relative_features(e)['full'];b=relative_features({k:v[:,order] for k,v in e.items()})['full'];np.testing.assert_allclose(a[:,order],b,atol=2e-6,equal_nan=True)
if __name__=='__main__':unittest.main()
