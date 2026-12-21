"""Verification of exact banked FeMoCo lookup building blocks."""
import unittest

import numpy as np

from banked_anf import build_banked, output_basis, polynomial_product, rank_terms
import test_compact_qrom as oracle_tests


class BankedAnfTests(unittest.TestCase):
    def test_exact_xor_and_cleanup(self):
        rng = np.random.default_rng(42)
        oracle = oracle_tests.CompactQromTests()
        for a in (7, 9, 23, 65):
            n = (a - 1).bit_length()
            for ell in range(1, n):
                for b in range(0, n-ell+1):
                    with self.subTest(rows=a, low=ell, bank=b):
                        compiler = lambda d, brot, unused: build_banked(d, brot, ell, b)
                        oracle.assert_oracle(rng.integers(0, 32, (a, 2)), 5, 1, compiler)

    def test_basis_reduction_with_arbitrary_input_words(self):
        rng = np.random.default_rng(4245)
        x = rng.integers(0, 16, (55, 2))
        d = np.column_stack((x, x[:, 0]^x[:, 1]))
        compiler = lambda delta, brot, unused: build_banked(delta, brot, 3, 1, compress_output=True)
        oracle_tests.CompactQromTests().assert_oracle(d, 4, 1, compiler)

    def test_algebra(self):
        rng = np.random.default_rng(39)
        for dims in ((0,3),(3,0),(13,8),(21,33)):
            a = rng.integers(0, 2, dims, dtype=np.uint8).astype(bool)
            recovered = np.zeros_like(a)
            for u, v in rank_terms(a):
                recovered[np.ix_(u, v)] ^= True
            np.testing.assert_array_equal(a, recovered)
        # xy times xz is xyz in the Boolean ring: exponent repetitions collapse.
        self.assertEqual(polynomial_product(1 << 3, 1 << 5), 1 << 7)
        base = rng.integers(0,2,(70,3),dtype=np.uint8).astype(bool)
        x = np.column_stack((base, base[:,0] ^ base[:,2], base[:,1] ^ base[:,2], base[:,1]))
        b, pairs = output_basis(x)
        for i,j in pairs:
            b[:,j] ^= b[:,i]
        np.testing.assert_array_equal(x,b)


if __name__ == "__main__":
    unittest.main()
