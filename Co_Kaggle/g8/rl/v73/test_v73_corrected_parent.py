"""Corrected V71 parent integration tests via the actual organizer PolicyAgent.

Synthetic public observations/seeded prior rate evidence only. No simulator,
training, calibration, heldout data, or performance claims.
"""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import v73_model as model
from build_v73 import (PARENT_SHA, TRAINING_PARENT_SHA, TRANSFER_THETA_SHA,
                       TRANSFER_CHECKPOINT_SHA, load_transferred_checkpoint)
from test_v73_gateway import gateway, call, obs, PARENT, V73, sha

HERE = Path(__file__).resolve().parent
SELECTED = HERE / '../../submissions/submission-nb - Version 73.ipynb'
CHECKPOINT = HERE / 'checkpoints/selected.json'


def empty(t, water):
    return obs(t, tank=water, room=296., outside=293., hour=1., now=0., soon=0., count=0.)


def active(t, water):
    return obs(t, tank=water, room=292., outside=280., hour=1., now=1., soon=1., count=1.)


def seed(g, start, rise=2.5, fall=.5):
    # Prior causal rate observations are fixture inputs, not learned real data.
    call(g, empty(0, start), True)
    p = g[0]._policy
    s, a, b = p.storage_safety, p.actor, p.baseline
    assert s.previous['native'] == 310. and not s.previous['modified']
    a.instant_boiler = False
    s.rise, s.fall = [rise]*3, [fall]*3
    s.rates = (rise, fall)
    s.rate_bounds = ((rise-s.EPS, rise+s.EPS), (fall-s.EPS, fall+s.EPS))
    s.days = {0:[True]*3, 1:[True]*3}
    s.previous['rates'] = s.rates
    return p, s, a, b


def target(g, out, baseline):
    return g[2]._v71_native(out['continuous_action'][baseline.water_supply], 310., 350.)


def assert_actions(test, aa, bb):
    for key in aa:
        test.assertEqual(aa[key].tobytes(), bb[key].tobytes(), key)


class CorrectedParentTests(unittest.TestCase):
    def test_selected_baked_weights_and_corrected_parent_exact(self):
        theta = load_transferred_checkpoint(CHECKPOINT)
        self.assertEqual(sha(PARENT), PARENT_SHA)
        self.assertEqual(sha(CHECKPOINT), TRANSFER_CHECKPOINT_SHA)
        self.assertEqual(model.theta_digest(theta), TRANSFER_THETA_SHA)
        with self.assertRaises(ValueError):
            model.load_checkpoint(CHECKPOINT, parent_sha256=PARENT_SHA)
        self.assertEqual(json.loads(CHECKPOINT.read_bytes())['parent_sha256'], TRAINING_PARENT_SHA)
        with gateway(SELECTED, 'corrected_selected') as baked, gateway(V73, 'corrected_injected') as inj:
            model.set_controller_weights(inj[2].TransferPolicy, theta, enabled=True)
            count = 0
            for i in range(40):
                x = obs(i, tank=350.-.2*(i%10), room=294.1+.08*i,
                        outside=298.+.1*i, hour=10., now=1., soon=1., count=1.)
                aa, bb = call(baked, x.copy(), i==0), call(inj, x.copy(), i==0)
                assert_actions(self, aa, bb)
                p, q = baked[0]._policy, inj[0]._policy
                self.assertEqual(p.storage_safety.report(), q.storage_safety.report())
                self.assertEqual(p.v73_statistics, q.v73_statistics)
                np.testing.assert_array_equal(p.actor._v73_theta, theta)
                self.assertFalse(p.actor._v73_theta.flags.writeable)
                self.assertTrue(p.actor._v73_active)
                count += 1
            self.assertEqual(count, 40)
            self.assertGreater(baked[0]._policy.v73_statistics['supported_calls'], 0)

    def test_transferred_selected_action_probe_no_performance_claim(self):
        # Fixed technical public observations, not the original FIT panel.
        changed = 0
        supported = 0
        target_rooms = 0
        fixtures = ((297.2,310.),(296.7,305.),(293.8,270.),(294.15,285.),(296.95,305.),(294.0,280.))
        for idx,(room,outside) in enumerate(fixtures):
            with gateway(PARENT, f'probe_parent_{idx}') as native, gateway(SELECTED, f'probe_selected_{idx}') as selected:
                for i in range(24):
                    x=obs(i,tank=350.,room=room,outside=outside)
                    aa,bb=call(native,x.copy(),i==0),call(selected,x.copy(),i==0)
                    changed+=int(any(aa[k].tobytes()!=bb[k].tobytes() for k in aa))
                d=selected[0]._policy.v73_statistics
                supported+=d['supported_calls']
                target_rooms+=d['target_rooms']
        self.assertGreater(supported,0)
        self.assertGreater(target_rooms,0)
        # No performance claim from absence/presence of action changes in
        # synthetic fixtures. Record the observed count, do not tune weights.
        print(f'transferred selected checkpoint technical probe: {changed}/144 changed actual gateway commands, {supported} supported calls, {target_rooms} changed room-target opportunities')

    def test_new_stall_abstains_in_same_decision_and_prepare_once(self):
        with gateway(PARENT, 'corrected_parent_stall') as a, gateway(SELECTED, 'corrected_residual_stall') as b:
            _, sa, _, ba = seed(a, 310.5)
            p, sb, actor, bb = seed(b, 310.5)
            self.assertFalse(sb.fault_latched)
            with patch.object(sb, 'prepare', wraps=sb.prepare) as prepare, \
                 patch.object(actor, '_v73_features', side_effect=AssertionError('residual used current contradictory rate evidence')):
                x = empty(1, 310.5)
                va, vb = call(a, x.copy()), call(b, x.copy())
                self.assertEqual(prepare.call_count, 1)
            assert_actions(self, va, vb)
            self.assertEqual(target(b, vb, bb), 310.)
            self.assertEqual(sa.report(), sb.report())
            self.assertEqual(sb.rate_transition_contradictions, 1)
            self.assertIsNone(sb.rates)
            self.assertFalse(sb.fault_latched)
            self.assertFalse(sb.previous['modified'])
            self.assertIsNone(p.actor._v73_predictions)
            self.assertTrue(p.actor._v73_storage_blocked)

    def test_new_retained_surplus_fault_abstains_before_residual(self):
        with gateway(PARENT, 'corrected_parent_sticky') as a, gateway(SELECTED, 'corrected_residual_sticky') as b:
            _, sa, _, ba = seed(a, 311.)
            p, sb, actor, bb = seed(b, 311.)
            # Empty native interval permits the same real corrected hold.
            va, vb = call(a, empty(1, 310.5)), call(b, empty(1, 310.5))
            assert_actions(self, va, vb)
            self.assertGreater(target(b, vb, bb), 310.)
            self.assertEqual(sa.report(), sb.report())
            self.assertFalse(sb.fault_latched)
            # The next contradictory measurement is first discovered *inside*
            # corrected prepare, not in the old pre-prepare V73 flag.
            with patch.object(sb, 'prepare', wraps=sb.prepare) as prepare, \
                 patch.object(p.actor, '_v73_features', side_effect=AssertionError('residual used newly faulted storage state')):
                va, vb = call(a, active(2, 310.5)), call(b, active(2, 310.5))
                self.assertEqual(prepare.call_count, 1)
            assert_actions(self, va, vb)
            self.assertEqual(sa.report(), sb.report())
            self.assertTrue(sb.fault_latched)
            self.assertTrue(sb.outstanding_unverified)
            self.assertEqual(sb.rate_transition_contradictions, 1)
            self.assertTrue(p.actor._v73_storage_blocked)
            self.assertEqual(target(b, vb, bb), 350.)

    def test_zero_heads_exact_corrected_uncertainty_endpoint_and_real_backup(self):
        for rise, expected_hold in ((5., False), (2.5, True)):
            with self.subTest(rise=rise), gateway(PARENT, f'parent_endpoint_{rise}') as a, gateway(V73, f'zero_endpoint_{rise}') as b:
                _, sa, _, ba = seed(a, 311., rise=rise)
                _, sb, _, bb = seed(b, 311., rise=rise)
                va, vb = call(a, empty(1, 310.5)), call(b, empty(1, 310.5))
                assert_actions(self, va, vb)
                self.assertEqual(sa.report(), sb.report())
                issued = target(b, vb, bb)
                self.assertEqual(issued>310., expected_hold)
                actual = b[2]._v71_slew(310.5, issued, rise, .5)
                va, vb = call(a, active(2, actual)), call(b, active(2, actual))
                assert_actions(self, va, vb)
                self.assertEqual(sa.report(), sb.report())
                self.assertEqual(sb.rejected_transactions, 0)
                self.assertEqual(sb.unprotected_active_gap_steps, 0)
                self.assertEqual(sb.compensated_active_steps, int(expected_hold))
                self.assertFalse(b[0]._policy.actor._v73_active)

if __name__ == '__main__':
    unittest.main()
