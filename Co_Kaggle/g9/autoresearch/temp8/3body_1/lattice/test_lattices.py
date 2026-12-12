import unittest
import numpy as np
from counter import lattice
from sliding import sliding_lattice
from walls import patch
from mobile import selection
from scipy.spatial import cKDTree
from pilot import margin
from refit import checks

class TestLattice(unittest.TestCase):
    def test_strict_row_geometry(self):
        for angle in [0.,.126,.31,.76]:
            p=sliding_lattice(8.9,angle,.375)
            i,j=cKDTree(p[:,:2]).query_pairs(2.**.5,output_type="ndarray").T
            self.assertGreater(margin(p[i],p[j]).min(),0.)
            self.assertTrue(all(c["reason"]=="ok" for c in checks(p).values()))

    def test_opposite_wall_fixture(self):
        side=6.4
        low=patch(side,1.2,0.,(.5,.5),0)
        high=patch(side,1.2,0.,(.5,.5),2)
        core=sliding_lattice(side,0.,0.)
        new,_=selection(core,np.r_[low,high],0.)
        self.assertGreaterEqual(len(new),len(core))
        self.assertTrue(all(c["reason"]=="ok" for c in checks(new).values()))

    def test_control_at_zero_rotation(self):
        self.assertEqual(len(lattice(3.9,0.,0.,0.)),9)
        self.assertEqual(len(sliding_lattice(3.9,0.,0.)),9)

if __name__=="__main__":
    unittest.main()
