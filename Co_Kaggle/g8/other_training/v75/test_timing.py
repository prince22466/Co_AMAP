"""Timing-only tests on the exact controller and actual organizer gateway.

Uses fictional public observations, not the physical simulator. Run with
V75_TIMING_PARENT and V75_TIMING_NOTEBOOK containing the timing-only fixture
or, optionally, the combined controller (turn off parity test for combined).
"""
import os
import math
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import gateway_fixture as t

PARENT=Path(os.environ['V75_TIMING_PARENT'])
CANDIDATE=Path(os.environ['V75_TIMING_NOTEBOOK'])


def frame(k, p, now=None, soon=None, **kw):
    x=t.obs(k, water=350., people=p, room1=292., room2=295., **kw)
    if now is not None:x[-3]=float(now)
    if soon is not None:x[-2]=float(soon)
    return x


class TimingTests(unittest.TestCase):
    def test_eod_gate_independent(self):
        with t.gateway(CANDIDATE,'eod') as g:
            h=g[2].v75_eod_off
            self.assertTrue(h(12,True,0.))
            self.assertFalse(h(11,True,0.))
            self.assertFalse(h(20,False,0.))
            for p in (1.,10.,math.nan,math.inf,-1.):
                self.assertFalse(h(12,True,p))
            self.assertTrue(g[2].V75_RESTORE_NATIVE_CLOSURE)
            self.assertFalse(g[2].V75_LEGACY_EOD)
            with patch.object(g[2],'V75_LEGACY_EOD',True):
                # Exact V71 condition is elapsed>=12 and near_eve; preserve
                # as diagnostic arm, not a proven-safe default.
                for p in (0.,1.,math.nan,math.inf):self.assertTrue(h(12,True,p))
                self.assertFalse(h(11,True,1.))
                self.assertFalse(h(12,False,1.))
                self.assertTrue(g[2].V75_RESTORE_NATIVE_CLOSURE)

    def test_ordinary_evening_positive_count_not_new_arrival(self):
        # Prior sampled room occupancy may remain in the public reading at the
        # first closed step. Reproduce the exact route difference from V74.
        with t.gateway(CANDIDATE,'evening') as g, t.gateway(PARENT,'old_evening') as p:
            before=19*12-1; after=before+1
            for j,k in enumerate((before,after,after+1)):
                x=frame(k,1.,now=j==0,soon=False)
                t.call(g,x.copy(),j==0);t.call(p,x.copy(),j==0)
                a,b=g[0]._policy.actor,p[0]._policy.actor
                if j==0:
                    self.assertTrue(a.ctx_now and b.ctx_now)
                else:
                    self.assertFalse(a._unscheduled_arrival)
                    self.assertFalse(a.ctx_now)
                    self.assertTrue(b._unscheduled_arrival)
                    self.assertTrue(b.ctx_now)

    def test_weekend_positive_arrival_preserved(self):
        with t.gateway(CANDIDATE,'weekend') as g:
            k=5*288+10*12
            x=frame(k,2.,now=False,soon=False)
            t.call(g,x,True);a=g[0]._policy.actor
            self.assertTrue(a._unscheduled_arrival)
            self.assertTrue(a.ctx_now)
            self.assertFalse(a.holiday_mode)

    def test_holiday_positive_arrival_preserved(self):
        with t.gateway(CANDIDATE,'holiday') as g:
            k=2*288+10*12
            t.call(g,frame(k-1,0.,now=False,soon=False),True)
            a=g[0]._policy.actor
            # Recreate an already-latched holiday. A genuinely positive count
            # must clear that latch and place the controller in service.
            a.holiday_mode=True;a._holiday_day=2
            t.call(g,frame(k,1.,now=False,soon=False))
            a=g[0]._policy.actor
            self.assertFalse(a.holiday_mode)
            self.assertIsNone(a._holiday_day)
            self.assertTrue(a._unscheduled_arrival)
            self.assertTrue(a.ctx_now)

    def test_business_hour_unscheduled_positive_arrival_preserved(self):
        with t.gateway(CANDIDATE,'weekday_unscheduled') as g:
            k=2*288+10*12
            t.call(g,frame(k,1.,now=False,soon=False),True)
            a=g[0]._policy.actor
            self.assertTrue(a.ctx_now)
            self.assertTrue(a._unscheduled_arrival)

    @unittest.skipIf(os.getenv('V75_COMBINED_FIXTURE')=='1','Timing-only parity requires other changes disabled')
    def test_both_ablation_switches_reproduce_parent(self):
        # Same fictional inputs and legal gateway entrypoint. This is purely
        # engineering parity for the isolated timing patch, not a performance test.
        with t.gateway(CANDIDATE,'disabled') as g,t.gateway(PARENT,'old_disabled') as p:
            with patch.object(g[2],'V75_RESTORE_NATIVE_CLOSURE',False):
                calls=(18*12-1,18*12,18*12+1,19*12-1,19*12,19*12+1,5*288+10*12)
                for j,k in enumerate(calls):
                    x=frame(k,1.,now=(k%288)<19*12,soon=False)
                    t.parity(t.call(g,x.copy(),j==0),t.call(p,x.copy(),j==0))

if __name__=='__main__':unittest.main(verbosity=2)
