"""Lightweight tests; the simulator audit is the separate run_panel.py command."""
import unittest
from pathlib import Path
import sys
import os
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect
from run_panel import read_manifest


class CollectorTests(unittest.TestCase):
    def test_retains_finite_opposite_directions_only(self):
        d = dict(best_idx=0, forecast_risk=False, costs=np.array([1., 2., np.inf, 3.]),
                 labels=["p10", "sat_291", "sat_289", "sat_293"], sat0=np.array([292., 291., 289., 293.]),
                 demand=np.array([-.3, 0.]))
        self.assertEqual(collect.alternative(d, 0), 1)
        self.assertEqual(collect.alternative(d, 1), 3)
        self.assertIsNone(collect.alternative(dict(d, forecast_risk=True), 0))
        self.assertIsNone(collect.alternative(dict(d, demand=np.array([-.6, .3])), 0))

    def test_opening_requires_next_date_vacancy_and_an_hour_of_followthrough(self):
        def row(day, occ):
            return dict(date=f"2023-06-{day}", occupied=occ)
        trace = [row(20, 2)] * 14 + [row(20, 0)] * 12 + [row(21, 2)] * 12
        self.assertEqual(collect.verified_opening(trace), 26)
        self.assertIsNone(collect.verified_opening(trace[:-1]))
        self.assertIsNone(collect.verified_opening([row(20, 0)]*12+[row(20, 1)]*12))
        self.assertIsNone(collect.verified_opening([row(20, 1)]*12+[row(21, 1)]*12))
        # Never backfill an invalid morning opening with an afternoon re-entry.
        self.assertIsNone(collect.verified_opening([row(20, 1)]*12+[row(21, 1)]*2
                                                  +[row(21, 0)]*12+[row(21, 1)]*12))

    def test_label_direction_units_and_physical_energy_separation(self):
        base = dict(parts=dict(zip(collect.COMPONENTS, [2., 1., 1., 5., 6., 0, 3])))
        alt = dict(parts=dict(zip(collect.COMPONENTS, [1., 1., 2., 7., 4., 1, 0])))
        norm, sums = collect.label([base]*48, [alt]*48, 48)
        self.assertEqual(norm, [-.25, 0., .25])
        self.assertEqual(sums["delta"], [-48, 0, 48, 96, -96, 48, -144])

    def test_interchange_features_use_only_controller_time_fields(self):
        d = dict(outside=300., returning=294., sat0=[295., 291.], recirc0=[.7, .7],
                 air0=[[.4,.4], [.2,.2]], real_high=297., current=np.array([296., 295.]),
                 idle=np.array([296.04, 295.04]), demand=np.array([-.3, 0.]))
        expected = [1., .5, .4, np.log1p(.3)/.7, -4/3, -4/3, np.log(.5)/.5]
        np.testing.assert_allclose(collect.features(d, 0, 1), expected, atol=1e-12)

    def test_zero_eligible_cases_are_retained_not_replaced(self):
        args = SimpleNamespace(spacing=8, scenario="building/strip")
        branches = collect.Branches(args, Path("."))
        self.assertEqual(branches.build_outputs(), ([], [], 0))

    @unittest.skipUnless(hasattr(os, "fork"), "offline collector needs POSIX")
    def test_wait_child_deadline_and_failure(self):
        pid = os.fork()
        if pid == 0:
            os._exit(3)
        self.assertEqual(collect.wait_child(pid, 3), 3)
        pid = os.fork()
        if pid == 0:
            time.sleep(5)
            os._exit(0)
        with self.assertRaises(TimeoutError):
            collect.wait_child(pid, .1)
        with self.assertRaises(ChildProcessError):
            os.waitpid(pid, 0)  # terminated, reaped, and not left behind

    def test_safety_window_extremes_not_averages_and_separate_hot_cold(self):
        rows = [dict(occupied=2, parts=dict(cold=1,hot=1), extreme_K=[0.35,1.8]),
                dict(occupied=3, parts=dict(cold=0,hot=1), extreme_K=[0.,0.2])]
        self.assertEqual(collect.safety_window(rows), dict(n=2, occupied_room_steps=5,
                         cold_room_steps=1, hot_room_steps=2, worst_cold_K=.35, worst_hot_K=1.8))

    def test_group_disjointness(self):
        self.assertEqual(len(read_manifest()), 5)


if __name__ == "__main__":
    unittest.main()
