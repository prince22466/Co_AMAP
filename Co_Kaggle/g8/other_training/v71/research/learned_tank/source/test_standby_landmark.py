"""Pure sparse knot/monotone/standby weighting contracts, no fitted model or data."""
import unittest
import numpy as np
from standby_landmark_residual import pava,monotone_fixed_prior,spells
class TestStandby(unittest.TestCase):
 def test_pava(self):
    np.testing.assert_array_equal(pava([0.,.6,.2,.9]),[0.,.4,.4,.9])
 def test_sparse_early_fixed_knot(self):
    p=np.asarray([.7,.1,.8,.2,.9,.4,.5,.5,.9]);n=np.asarray([0.,0.,0.,0.,.3,.3,.3,.7,.7]);mask=np.asarray([False,False,True,True,False,True,True,False,True])
    z=monotone_fixed_prior(p,n,mask)
    np.testing.assert_array_equal(z[~mask],n[~mask]);self.assertTrue(np.all(np.diff(z)>=0))
    self.assertTrue(np.all(z<=1.));self.assertTrue(np.all(z>=0.))
 def test_no_supported_horizon_exact_native(self):
    n=np.linspace(0,1,9);np.testing.assert_array_equal(monotone_fixed_prior(1.-n,n,np.zeros(9,bool)),n)
 def test_contiguous_spell_identity(self):
    np.testing.assert_array_equal(spells([0,1,1,0,1,0,0,1]),[-1,0,0,-1,1,-1,-1,2])
if __name__=='__main__':unittest.main()
