import unittest
import numpy as np
from angle_gauge import gauge_words, remove_positive_right_angles

class AngleGaugeTest(unittest.TestCase):
    def assert_gauge(self, words, edges, bits):
        new,error=gauge_words(words,edges,bits)
        self.assertLess(error,1e-12)
        self.assertTrue(np.all((((new>>(bits-1))^(new>>(bits-2)))&1)==0))

    def test_many_quantized_right_angles(self):
        edges=np.array([[0,1],[0,2],[1,3],[2,4],[1,5],[2,6]])
        g=np.random.default_rng(20261220)
        for bits in (3,7,12):
            values=np.array([0,1,1<<(bits-2),1<<(bits-1),3<<(bits-2),(1<<bits)-1])
            self.assert_gauge(g.choice(values,size=(2048,len(edges))),edges,bits)
    def test_random_full_turn_words(self):
        edges=np.array([[0,1],[0,2],[0,3],[1,4],[3,5],[4,6],[1,7]])
        g=np.random.default_rng(18)
        for bits in (3,7,12):
            self.assert_gauge(g.integers(0,1<<bits,size=(2048,len(edges))),edges,bits)
    def test_domain_reject(self):
        with self.assertRaises(ValueError):
            remove_positive_right_angles(np.array([[16]]),np.array([[0,1]]),5)
        with self.assertRaises(ValueError):
            remove_positive_right_angles(np.array([[0,1]]),np.array([[1,2],[0,1]]),5)

if __name__=="__main__":
    unittest.main()
