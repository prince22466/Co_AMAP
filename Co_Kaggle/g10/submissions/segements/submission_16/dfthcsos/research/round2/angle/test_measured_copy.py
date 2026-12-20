"""Arbitrary-target and cleanup checks for compact FeMoCo angle compilation."""
import unittest

import numpy as np

from measured_copy import basis_columns, build_measured, make_plan
import test_compact_qrom as prior_checks


class MeasuredCopyTests(unittest.TestCase):
    def test_exact_xor_and_measurement_phase(self):
        rng = np.random.default_rng(42)
        oracle = prior_checks.CompactQromTests()
        for a in (3, 7, 9, 23, 65):
            n = (a - 1).bit_length()
            for ell in range(1, n):
                with self.subTest(rows=a, low_width=ell):
                    oracle.assert_oracle(rng.integers(0,32,(a,2)), 5, ell, build_measured)

    def test_zero_rank_and_repeat_row(self):
        oracle = prior_checks.CompactQromTests()
        for v in (0, 7):
            d = np.full((17,3),v)
            for ell in range(1,5):
                oracle.assert_oracle(d, 4, ell, build_measured)

    def test_exact_basis(self):
        r = np.random.default_rng(37)
        y = r.integers(0,2,(70,3),dtype=np.int8)
        f = np.column_stack((y, y[:,0]^y[:,2],y[:,1],np.zeros(70)))
        basis, C = basis_columns(f.astype(bool))
        np.testing.assert_array_equal((basis.astype(int) @ C.astype(int)) % 2, f)
        self.assertEqual(len(C),3)

    def test_toffoli_counters(self):
        r = np.random.default_rng(6)
        delta = r.integers(0,256,(321,5))
        plan = make_plan(delta,8,3)
        c = build_measured(delta,8,3,plan=plan)
        self.assertEqual(c.operation_statistics().num_toffoli_like,plan.toffoli)
        self.assertLessEqual(c.num_qubits,128)


if __name__=="__main__":
    unittest.main()
