import unittest
import numpy as np
from reuse_cut import build, cut


class TestWholeGroup(unittest.TestCase):
    def test_cross_row_escape(self):
        target=np.array([[1.,.1],[.1,1.]])
        old=np.array([[[1.,0.]],[[0.,1.]]])
        w=build(target,old,4)
        same=cut(target,w,old,gate=.02)
        joint=cut(target,w,[np.eye(2)],gate=.02)
        self.assertTrue(same["rejected"])
        self.assertFalse(joint["rejected"])
        self.assertAlmostEqual(joint["max_positive_compression_Ha"],.1,places=7)

    def test_new_span_shift_is_not_identity(self):
        target=np.diag([1.,.1])
        old=np.array([[[1.,0.]]])
        w=build(target,old,1)
        d=cut(target,w,np.array([[[0.,1.]]]),gate=.02)
        self.assertAlmostEqual(d["max_positive_compression_Ha"],.1)
        self.assertFalse(d["rejected"])

if __name__=="__main__":
    unittest.main()
