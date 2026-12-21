"""Known-answer and whole-word constraints for inactive angular completions."""
import unittest
import numpy as np
from asym_precision import decode
from unused_completion import dead_angles,complete

class CompletionKnownAnswer(unittest.TestCase):
    def test_dead_angle_when_parent_exactly_zero(self):
        edges=np.array([[0,1],[0,2],[1,3]],dtype=int)
        # 0 -> 1 has a PI/2 rotation, so 0->2 can be any physical angle.
        words=np.array([[8,11,6],[0,12,17]],dtype=int)
        mask=dead_angles(words,edges)
        np.testing.assert_array_equal(mask,np.array([[0,1,0],[0,0,1]],dtype=bool))
        x=decode(words,edges,5)
        for label in ('identity','zero','carry','reverse','nearest','bank-nearest','separable-4','separable-5','separable-6','separable-7'):
            t=complete(words,mask,label)
            np.testing.assert_array_equal(t[~mask],words[~mask])
            np.testing.assert_allclose(decode(t,edges,5),x,atol=1.e-15,rtol=0.)
    def test_across_adjacent_word_batches(self):
        rng=np.random.default_rng(515)
        edges=np.array([(k//2,k) for k in range(1,76)],dtype=int)
        words=rng.integers(0,32,(620,75),dtype=np.int64)
        mask=dead_angles(words,edges)
        x=decode(words,edges,5)
        for label in ('nearest','carry','reverse','separable-5'):
            tab=complete(words,mask,label)
            np.testing.assert_allclose(decode(tab,edges,5),x,atol=1.e-15,rtol=0.)
            np.testing.assert_array_equal(dead_angles(tab,edges),mask)

if __name__=='__main__':unittest.main()
