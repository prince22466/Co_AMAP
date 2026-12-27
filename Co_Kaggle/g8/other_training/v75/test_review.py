"""Actual organizer-gateway tests for V75 review changes."""
from pathlib import Path
import math
import os
import unittest
from unittest.mock import patch
import gateway_fixture as g

NOTEBOOK=Path(os.environ['V75_NOTEBOOK'])

def frame(k, p, now=False, clock=True):
    x=g.obs(k,water=350.,people=p,clock=clock,room1=292.,room2=295.)
    x[-3]=float(now)
    x[-2]=0.
    return x

class Review(unittest.TestCase):
    def assert_service(self,gw,expected):
        a=gw[0]._policy.actor
        self.assertEqual(bool(a.ctx_now),expected)
        self.assertEqual(bool(a._unscheduled_arrival),expected)

    def test_persistent_after_close(self):
        with g.gateway(NOTEBOOK,'late_persistent') as gw:
            k=19*12
            g.call(gw,frame(k-1,2.,True),True)
            for i in range(3):
                g.call(gw,frame(k+i,2.))
                self.assert_service(gw,i==2)

    def test_late_reopen(self):
        with g.gateway(NOTEBOOK,'late_reopen') as gw:
            k=20*12
            g.call(gw,frame(k,0.),True)
            self.assert_service(gw,False)
            g.call(gw,frame(k+1,2.))
            self.assert_service(gw,True)

    def test_no_stale_positive_evidence(self):
        with g.gateway(NOTEBOOK,'late_gap') as gw:
            k=20*12
            g.call(gw,frame(k,2.),True)
            g.call(gw,frame(k+1,2.))
            self.assert_service(gw,False)
            g.call(gw,frame(k+3,2.))
            self.assert_service(gw,False)
            # Duplicate clock and invalid aggregate cannot bridge a run.
            g.call(gw,frame(k+3,2.))
            g.call(gw,frame(k+4,2.))
            self.assert_service(gw,False)
            g.call(gw,frame(k+5,math.nan))
            g.call(gw,frame(k+6,2.))
            self.assert_service(gw,False)

    def test_constructor_and_step_failures(self):
        with g.gateway(NOTEBOOK,'learned_alloc') as gw:
            backend=gw[2].V72Backend
            with patch.object(gw[2],'V72Backend',side_effect=MemoryError):
                g.call(gw,g.obs(85,people=2.),True)
                a=gw[0]._policy.actor
                self.assertIsNone(a._v72_model)
                self.assertIsNone(a._v72_prediction)
            g.call(gw,g.obs(86,people=2.))
            a=gw[0]._policy.actor
            self.assertIsInstance(a._v72_model,backend)
            with patch.object(backend,'step',side_effect=MemoryError):
                g.call(gw,g.obs(87,people=2.))
                a=gw[0]._policy.actor
                self.assertIsNone(a._v72_model)
                self.assertIsNone(a._v72_prediction)
            g.call(gw,g.obs(88,people=2.))
            self.assertIsInstance(gw[0]._policy.actor._v72_model,backend)

    def test_reset_failure(self):
        with g.gateway(NOTEBOOK,'learned_reset') as gw:
            # Patch class reset (tank transactions can deepcopy the actor).
            g.call(gw,g.obs(84,people=2.),True)
            backend=gw[2].V72Backend
            with patch.object(backend,'reset',side_effect=MemoryError):
                g.call(gw,g.obs(86,people=2.))
                self.assertIsNone(gw[0]._policy.actor._v72_model)
            g.call(gw,g.obs(87,people=2.))
            self.assertIsInstance(gw[0]._policy.actor._v72_model,backend)

if __name__=='__main__':unittest.main(verbosity=2)
