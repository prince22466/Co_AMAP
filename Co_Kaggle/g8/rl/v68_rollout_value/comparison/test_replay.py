"""Small checks that score reporting preserves each original uncertainty corner."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from replay_original import robust_parts


class ReplayTests(unittest.TestCase):
    def test_components_use_the_same_worst_total_corner_not_separate_maxima(self):
        actor=SimpleNamespace(_observed_rollout=(np.array([[10.,7.]]),
                        np.array([[8.,9.]]),np.array([True])))
        d=dict(self=actor,costs=np.array([9.]))
        out=robust_parts(d,0)
        self.assertEqual(out["corner"],1)
        self.assertEqual(out["operating"],7.)
        self.assertEqual(out["terminal"],2.)
        self.assertEqual(out["operating"]+out["terminal"],d["costs"][0])

    def test_reject_raw_cost_mismatch(self):
        actor=SimpleNamespace(_observed_rollout=(np.array([[10.,7.]]),
                        np.array([[8.,9.]]),np.array([True])))
        with self.assertRaises(ValueError):
            robust_parts(dict(self=actor,costs=np.array([8.])),0)

    def test_reject_infeasible_candidate(self):
        actor=SimpleNamespace(_observed_rollout=(np.array([[10.,7.]]),
                        np.array([[8.,9.]]),np.array([False])))
        with self.assertRaises(ValueError):
            robust_parts(dict(self=actor,costs=np.array([9.])),0)

if __name__ == "__main__":
    unittest.main()
