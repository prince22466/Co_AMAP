import unittest
import numpy as np
from decoded_support import exact_support, floors

class TestSupport(unittest.TestCase):
    def test_axis_moves_and_dead_branches(self):
        edges=np.array([[0,1],[0,2],[1,3]])
        words=np.array([[0,0,9],[16,5,16],[8,0,8],[32,16,19],[48,7,0]])
        expected=np.array([[1,0,0,0],[0,0,0,1],[1,1,0,1],[0,0,1,0],[0,1,0,0]])
        np.testing.assert_array_equal(exact_support(words,edges,6),expected)
    def test_pooled_cross_block(self):
        i,j=np.tril_indices(3)
        f=np.array([[[1,0,0]],[[0,1,0]]],dtype=bool)
        t=np.zeros((len(i),len(i)))
        t[0,2]=t[2,0]=1.
        d=floors(t,i,j,f)
        self.assertAlmostEqual(d["group_exact_support_floor_Ha"],np.sqrt(2))
        self.assertEqual(d["pooled_exact_support_floor_Ha"],0.)
    def test_order_guard(self):
        with self.assertRaises(ValueError):
            exact_support(np.array([[6,7]]),np.array([[1,2],[0,1]]),6)
if __name__=="__main__":
    unittest.main()
