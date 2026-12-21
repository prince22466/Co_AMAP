"""Exhaustive mixed precision known-answer test on a nontrivial tree."""
import unittest
from itertools import product
import numpy as np
from pair_support import admissible_pairs,tree_support
from asym_precision import decode

class StructuralProofTest(unittest.TestCase):
    def test_exact_row_support(self):
        edges=np.array([[0,1],[0,2],[1,3],[2,4]],dtype=int)
        rng=np.random.default_rng(782)
        t=rng.integers(0,32,(1000,len(edges)),dtype=np.int64)
        np.testing.assert_array_equal(tree_support(t,edges,5),abs(decode(t,edges,5))>1.e-12)
    def test_reachable_pair_arbitrary_words_at_schedule(self):
        edges=np.array([[0,1],[0,2],[1,3],[2,4]],dtype=int)
        for q in product((1,2,3),repeat=len(edges)):
            a=np.array(list(product(*(range(0,8,8>>b) for b in q))))
            support=tree_support(a,edges,3).astype(int)
            np.testing.assert_array_equal((support.T@support)>0,admissible_pairs(q,edges))

if __name__=='__main__':unittest.main()
