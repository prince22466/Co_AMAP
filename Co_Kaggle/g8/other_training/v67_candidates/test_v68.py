"""Causal recovery checks (isolate recovery from the companion holiday change)."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from Co_Kaggle.g8.submissions.test_v67_weekend import observation, policy
from Co_Kaggle.g8.rl.v67_candidates.export import load_controller


class ObservedRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ns = load_controller(67)
        cls.v67_actor = ns["AdaptiveBuildingActor"]
        src = Path(__file__).with_name("v68.py")
        exec(compile(src.read_text(), str(src), "exec"), ns)
        cls.v68_actor = ns["AdaptiveBuildingActor"]

    def setUp(self):
        self.p, self.base = policy(67), policy(67)
        self.p.actor = self.v68_actor(self.p.actor.parent)
        # 3h35m until a normal weekday opening: before V67's 3h dynamic band.
        self.p.get_action(observation(2, 2+5/12, 282))
        self.base.get_action(observation(2, 2+5/12, 282))
        self.a = self.p.actor

    def records(self, rate=.1, count=3, weather=270., tank=350., temp=282., age=1):
        self.a._v68_samples = [
            (self.a.response.steps-age-k, np.array([weather]), tank,
             np.array([temp]), np.array([rate])) for k in range(count)
        ]

    def band(self):
        return self.a._night_setback_band(self.p.baseline, *self.p.baseline.comfort)

    def test_supported_cold_room_changes_delivered_commands_not_just_plan(self):
        self.records()
        obs = observation(2, 2.5, 282)
        old = self.base.get_action(obs)
        new = self.p.get_action(obs)
        self.assertGreater(self.a.v68_target_raises, 0)
        self.assertFalse(all(np.array_equal(new[k], old[k]) for k in old))
        current = self.a.response.material_forecast[0][0]
        self.assertGreater(self.band()[0][0], current)
        self.assertLessEqual(self.band()[0][0], current + .100001)

    def test_measured_history_learned_through_get_action(self):
        # Exogenous sensor replay: not a simulator score or proof the policy
        # can improve temperature. No seeded history or model-state edits.
        p, old = policy(67), policy(67)
        p.actor = self.v68_actor(p.actor.parent)
        changed = []
        for tick in range(72):
            clock = 21. + tick / 12
            obs = observation(1 if clock < 24 else 2, clock % 24, 274. + .12 * tick)
            a, b = p.get_action(obs.copy()), old.get_action(obs.copy())
            if any(not np.array_equal(a[k], b[k]) for k in a):
                changed.append(tick)
        self.assertEqual(changed, list(range(60, 72)))
        self.assertEqual(p.actor.v68_target_raises, 12)

    def test_unsupported_or_recoverable_rooms_match_v67(self):
        expected = self.band()
        for case in [dict(count=2), dict(weather=280), dict(tank=335),
                     dict(temp=287), dict(age=2021), dict(rate=.5), dict(rate=-.1)]:
            with self.subTest(case=case):
                self.records(**case)
                for a, b in zip(self.band(), expected):
                    np.testing.assert_array_equal(a, b)
        self.records()
        for hours in [1.5, 2.9999, 3.0, 4.0001]:
            self.a.weekday_recovery_hours = hours
            actual = self.band()
            orig = self.v67_actor._night_setback_band(
                self.a, self.p.baseline, *self.p.baseline.comfort)
            for a, b in zip(actual, orig):
                np.testing.assert_array_equal(a, b)

    def test_one_room_per_shared_handler_and_occupied_veto(self):
        r = self.a.response
        r.last = np.array([282., 283.])
        r.gain = np.array([.1, .1])
        r.material_forecast = (r.last, r.last)
        self.a.slices[id(self.p.baseline.ahus[0])] = slice(0, 2)
        self.a._v68_samples = [
            (r.steps, np.array([270.]), 350., r.last, np.array([.1, .1]))
            for _ in range(3)
        ]
        orig = self.v67_actor._night_setback_band(self.a, self.p.baseline, 294, 297)
        low, high = self.band()
        self.assertGreater(low[0], orig[0][0])
        self.assertEqual(low[1], orig[0][1])
        np.testing.assert_array_equal(high, orig[1])
        for people in (1., float("nan")):
            self.a.ctx_people = people
            np.testing.assert_array_equal(self.band()[0], orig[0])

    def test_credit_sustained_commands_two_calls_later_and_clear_on_reset(self):
        # Exercise only the bookkeeping around the trusted V67 action; strength
        # and the response are synthetic. At t=3 the instrument sees cmd t=1.
        actor, base = self.a, self.p.baseline
        actor._v68_command_fifo = [None, None]
        actor._v68_previous_strong = None
        actor._v68_samples.clear()
        actor.response.last_delta = np.array([.15])
        actor.prev_now, actor.ctx_people = False, 0
        with patch.object(self.v67_actor, "apply", return_value={"example": 1}):
            for t, effective in enumerate([.7, .7, .1, .1]):
                actor.previous_valves = np.array([effective])
                actor.apply(base, observation(2, 2.5+t/12, 282), None)
                self.assertEqual(len(actor._v68_samples), int(t==3))
        self.assertEqual(actor._v68_samples[0][-1][0], .15)
        actor.reset()
        self.assertEqual(actor._v68_samples, [])
        self.assertEqual(actor._v68_command_fifo, [None, None])

    def test_clock_gap_does_not_credit_stale_lagged_command(self):
        actor, base = self.a, self.p.baseline
        actor.response.last_delta = np.array([.15])
        actor.prev_now, actor.ctx_people = False, 0
        with patch.object(self.v67_actor, "apply", return_value={"example": 1}):
            for minute in (30, 35, 40, 55):
                actor.previous_valves = np.array([.7])
                actor.apply(base, observation(2, 2 + minute/60, 282), None)
        self.assertEqual(actor._v68_samples, [])
        self.assertEqual(actor._v68_command_fifo, [None, None])

    def test_tank_change_does_not_relabel_old_warming_as_hot_tank_evidence(self):
        actor, base = self.a, self.p.baseline
        actor.response.last_delta = np.array([.15])
        actor.prev_now, actor.ctx_people = False, 0
        with patch.object(self.v67_actor, "apply", return_value={"example": 1}):
            for i, tank in enumerate((320., 320., 320., 330.)):
                actor.previous_valves = np.array([.7])
                actor.ctx_tank = tank
                actor.apply(base, observation(2, 2.5+i/12, 282), None)
        self.assertEqual(actor._v68_samples, [])
