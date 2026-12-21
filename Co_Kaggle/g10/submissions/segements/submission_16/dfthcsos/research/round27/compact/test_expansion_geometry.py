"""Small geometry controls; FeMoCo checks are in the round's lookup receipts."""
import unittest
import numpy as np
from affine_tiles import tile
from orbital_clique import family
from quantized_pursuit import PairBasis

class TestExpansionGeometry(unittest.TestCase):
    def test_affine_cube(self):
        base=np.array([19,7,2,31,8],dtype=int)
        parents=np.tile(base,(4,1))
        parents[np.arange(4),np.arange(4)] ^= 13
        A=tile(base,parents)
        self.assertEqual(len(np.unique(A,axis=0)),16)
        np.testing.assert_array_equal(A[0],base)
        for k in range(4):np.testing.assert_array_equal(A[1<<k],parents[k])
        for i in range(16):
            for j in range(16):
                np.testing.assert_array_equal(A[i]^A[j]^base,A[i^j])

    def test_exact_orbital_clique_span(self):
        pair=PairBasis(6)
        S=(0,2,4,5)
        for sign in (0,1,2):
            for order in ('lex','interleaved'):
                F=pair.feature(family(pair,S,sign,order))
                keep=np.isin(pair.i,S)&np.isin(pair.j,S)
                self.assertEqual(F.shape[0],10)
                np.testing.assert_array_equal(F[:,~keep],0.)
                self.assertEqual(np.linalg.matrix_rank(F[:,keep]),10)

if __name__=='__main__':unittest.main()
