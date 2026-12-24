"""Actual organizer gateway regressions for two e119 review findings.

Both historical defects deliberately reproduced on the exact frozen e119
notebook. The observations and prior evidence are synthetic; no simulator,
benchmark, training or heldout data. No mutation to published e119.
"""
import hashlib
import math
import os
from pathlib import Path
import unittest
import numpy as np
try:
    from .test_v71 import organizer, call, observation, V71
except ImportError:
    from test_v71 import organizer, call, observation, V71

PUBLISHED=Path(os.environ.get("V71_PUBLISHED",
 Path(__file__).resolve().parent/"experiments/historical_e119/candidate.ipynb"))
PUBLISHED_SHA="e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23"
assert hashlib.sha256(PUBLISHED.read_bytes()).hexdigest()==PUBLISHED_SHA


def empty(t,water):
    return observation(t,water=water,room=296.,outdoor=293.,now=0.,soon=0.,people=0.,hour=1.,day=2)


def active(t,water):
    return observation(t,water=water,room=292.,outdoor=280.,now=1.,soon=1.,people=1.,hour=1.,day=2)


def seed(g,start,rise=2.5,fall=.5):
    """Known contiguous prior rate evidence; gateway naturally chooses floor."""
    call(g,empty(0,start),True)
    p=g[0]._policy;s=p.storage_safety;a=p.actor;b=p.baseline
    assert s.previous["native"]==310. and not s.previous["modified"]
    a.instant_boiler=False;s.rise=[rise]*3;s.fall=[fall]*3
    s.rates=(rise,fall);s.rate_bounds=((rise-s.EPS,rise+s.EPS),(fall-s.EPS,fall+s.EPS))
    s.days={0:[True,True,True],1:[True,True,True]}
    # The fixture injects the known prior evidence following initial reset.
    # Keep prev's supported center identical to the already-existing history.
    s.previous["rates"]=s.rates
    return p,s,a,b


def target(g,out,b):
    return g[2]._v71_native(out["continuous_action"][b.water_supply],310.,350.)


class ReviewPatchTests(unittest.TestCase):
    def test_published_stale_stall_admits_hold_reproduction(self):
        with organizer(PUBLISHED,"old_stall") as g:
            _,s,_,b=seed(g,310.5)
            out=call(g,empty(1,310.5))
            self.assertEqual(target(g,out,b),310.0009765625)
            self.assertEqual(s.hold_steps,1)
            self.assertFalse(s.fault_latched)
            self.assertEqual(s.rates,(2.5,.5))
            print("published stalled cooling -> unsafe stale-support floor hold",target(g,out,b))

    def test_corrected_stale_stall_invalidates_support_before_admission(self):
        with organizer(V71,"new_stall") as g:
            _,s,_,b=seed(g,310.5)
            out=call(g,empty(1,310.5))
            self.assertEqual(target(g,out,b),310.)
            self.assertEqual(s.hold_steps,0)
            self.assertEqual(s.rate_transition_contradictions,1)
            self.assertEqual(s.rise,[]);self.assertEqual(s.fall,[])
            self.assertIsNone(s.rates);self.assertIsNone(s.rate_bounds)
            self.assertFalse(s.fault_latched);self.assertFalse(s.outstanding_unverified)
            self.assertFalse(s.previous["modified"])
            # New causal transitions may establish new evidence: no
            # indefinite fault from a no-surplus native contradiction.
            out=call(g,active(2,310.))
            self.assertEqual(target(g,out,b),350.)
            for t,water in enumerate((312.5,315.,317.5),3):
                out=call(g,active(t,water))
                self.assertEqual(target(g,out,b),350.)
            self.assertEqual(s.rise,[2.5]*3)
            # A non-occupied warm interval issues the native floor and
            # accumulates new full observed cooling steps.
            out=call(g,empty(6,320.))
            self.assertEqual(target(g,out,b),310.)
            for t,water in enumerate((319.5,319.,318.5),7):
                out=call(g,empty(t,water))
                self.assertEqual(target(g,out,b),310.)
            self.assertEqual(s.fall,[.5]*3)
            self.assertEqual(s.rates,(2.5,.5))
            self.assertFalse(s.fault_latched)
            print("fixed stalled cooling -> floor, no fault, fresh three+three support")

    def test_published_five_kelvin_endpoint_rejects_active_backup(self):
        with organizer(PUBLISHED,"old_endpoint") as g:
            _,s,_,b=seed(g,311.,rise=5.)
            out=call(g,empty(1,310.5));issued=target(g,out,b)
            self.assertEqual(issued,310.0020751953125)
            self.assertEqual(s.rate_bounds[0][1],5.+s.EPS)
            actual=g[2]._v71_slew(310.5,issued,5.,.5)
            out2=call(g,active(2,actual))
            self.assertEqual(target(g,out2,b),350.)
            self.assertTrue(s.fault_latched)
            self.assertEqual(s.rejected_transactions,1)
            self.assertEqual(s.unprotected_active_gap_steps,1)
            print("published 5K endpoint -> hold",issued,"then rejected active backup")

    def test_corrected_endpoint_denies_hold_without_late_gap(self):
        with organizer(V71,"new_endpoint") as g:
            _,s,_,b=seed(g,311.,rise=5.)
            out=call(g,empty(1,310.5))
            self.assertEqual(target(g,out,b),310.)
            self.assertIsNone(s.rates);self.assertIsNone(s.rate_bounds)
            self.assertEqual(s.hold_steps,0)
            self.assertFalse(s.fault_latched)
            self.assertEqual(s.rate_transition_contradictions,0)
            out2=call(g,active(2,310.))
            self.assertEqual(target(g,out2,b),350.)
            self.assertEqual(s.active_gap_steps,0)
            self.assertEqual(s.rejected_transactions,0)
            self.assertEqual(s.unprotected_active_gap_steps,0)
            self.assertFalse(s.fault_latched)
            print("fixed 5K endpoint -> native floor, no late active gap")
        # A fall-rate upper endpoint is subject to identical admission logic.
        with organizer(V71,"new_endpoint_fall") as g:
            _,s,_,b=seed(g,315.5,rise=2.5,fall=5.)
            out=call(g,empty(1,310.5))
            self.assertEqual(target(g,out,b),310.)
            self.assertIsNone(s.rates);self.assertIsNone(s.rate_bounds)
            self.assertEqual(s.hold_steps,0)
            self.assertFalse(s.fault_latched)

    def test_supported_real_positive_hold_and_immediate_active_service(self):
        with organizer(V71,"new_positive") as g:
            _,s,_,b=seed(g,311.)
            out=call(g,empty(1,310.5));issued=target(g,out,b)
            self.assertEqual(issued,310.0009765625)
            self.assertEqual(s.hold_steps,1)
            self.assertTrue(g[2]._v71_rate_bounds_valid(s.rate_bounds,s.rates))
            actual=g[2]._v71_slew(310.5,issued,2.5,.5)
            self.assertGreater(actual,310.)
            out2=call(g,active(2,actual))
            self.assertEqual(target(g,out2,b),350.)
            self.assertEqual(s.active_gap_steps,1)
            self.assertEqual(s.compensated_active_steps,1)
            self.assertEqual(s.unprotected_active_gap_steps,0)
            self.assertEqual(s.rejected_transactions,0)
            self.assertFalse(s.fault_latched)
            self.assertGreater(s.max_gap_K,0.)
            print("fixed supported 2.5/0.5 -> genuine hold",issued,"and verified immediate active backup")

    def test_contradiction_with_outstanding_retention_is_sticky(self):
        with organizer(V71,"new_sticky") as g:
            p,s,_,b=seed(g,311.)
            out=call(g,empty(1,310.5))
            self.assertGreater(target(g,out,b),310.)
            # Prior issued actual cooling target would predict ~310.001 K.
            # Intentionally fabricate a stalled physical sensor.
            out2=call(g,active(2,310.5))
            self.assertTrue(s.fault_latched)
            self.assertTrue(s.outstanding_unverified)
            self.assertEqual(s.rate_transition_contradictions,1)
            self.assertEqual(s.reference_mismatch_steps,1)
            self.assertEqual(s.rise,[]);self.assertEqual(s.fall,[])
            self.assertEqual(target(g,out2,b),350.)
            self.assertGreaterEqual(s.unverified_active_steps,1)
            self.assertIs(p.storage_safety,s)
            call(g,observation(3,water=313.,room=np.nan,hour=1.,day=2))
            self.assertTrue(s.fault_latched)
            self.assertTrue(s.outstanding_unverified)
            self.assertEqual(s.rate_transition_contradictions,1)

    def test_partial_direction_stall_and_legal_uncertainty_domain(self):
        with organizer(V71,"partial") as g:
            _,s,_,b=seed(g,310.5)
            # Falling rate already identified, rise still unsupported.
            s.rise=[];s.rates=None;s.rate_bounds=None;s.previous["rates"]=None
            out=call(g,empty(1,310.5))
            self.assertEqual(target(g,out,b),310.)
            self.assertEqual(s.rate_transition_contradictions,1)
            self.assertEqual(s.fall,[])
            self.assertFalse(s.fault_latched)
            max_slew=5.
            self.assertIsNone(s._supported_interval([max_slew]*3))
            self.assertIsNone(s._supported_interval([max_slew-.5*s.EPS]*3))
            self.assertIsNone(s._supported_interval([s.EPS]*3))
            boundary=max_slew-s.EPS
            mid,bounds=s._supported_interval([boundary]*3)
            self.assertEqual(bounds[1],5.)
            self.assertTrue(g[2]._v71_rate_bounds_valid((bounds,(.49,.51)),(mid,.5)))
            for invalid in (None,((0.,.5),(.1,.2)),((2.,1.),(.1,.2)),((4.9,5.+s.EPS),(.1,.2)),((1.,2.),(math.nan,.2))):
                self.assertFalse(g[2]._v71_rate_bounds_valid(invalid))


if __name__=="__main__":unittest.main(verbosity=2)
