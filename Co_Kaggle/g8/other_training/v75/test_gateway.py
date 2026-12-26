"""V75 executable organizer-gateway contract tests on fictional observations.

These are software fixtures, not a simulator score or energy-saving claim.
"""
import os
from pathlib import Path
import unittest
import numpy as np
import gateway_fixture as g

BASE=Path(os.environ['V74_BASE_NOTEBOOK'])
CANDIDATE=Path(os.environ['V75_NOTEBOOK'])
DISABLED=Path(os.environ['V75_DISABLED_NOTEBOOK'])

class GatewayTests(unittest.TestCase):
    def test_all_disabled_preserves_parent(self):
        # Match the entire emitted action in a fictional daily clock through opening,
        # working hours, closing, and a repeated/invalid observation.
        with g.gateway(BASE,'v74') as old, g.gateway(DISABLED,'v75_disabled') as new:
            water=350.
            for i,t in enumerate(list(range(288))+[288,288,289,290]):
                x=g.obs(t,water=water,people=None,clock=i!=290,room1=293.7 if t%2 else 295.1)
                a=g.call(old,x.copy(),start=i==0); b=g.call(new,x.copy(),start=i==0)
                g.parity(a,b)
                water=330.+20.*float(a['continuous_action'][3])
    def test_enabled_legal_and_prediction_api(self):
        # Both daytime and evening statuses and missing sensor input are handled by
        # the actual organizer entry point. This does not model plant dynamics.
        with g.gateway(CANDIDATE,'v75_enabled') as new:
            water=350.
            for i,t in enumerate(range(288)):
                x=g.obs(t,water=water,room1=293.7 if t%2 else 295.1)
                if t==175: x[6]=np.nan
                a=g.call(new,x,start=i==0)
                water=330.+20.*float(a['continuous_action'][3])
            p=new[0]._policy
            self.assertTrue(callable(p.get_occupancy_prediction))
            self.assertTrue(callable(p.get_planning_intent))
            self.assertTrue(p.baseline._v73_complete_mapping)
            self.assertIsNotNone(p.actor)
            # A transition clock discontinuity must still produce a legal action.
            g.call(new,g.obs(300,water=water))
    def test_source_pins(self):
        import hashlib
        self.assertEqual(hashlib.sha256(BASE.read_bytes()).hexdigest(),'89c2997b3088911a1808d21035c318ffdc364c519e25dbd76b76a4058df40536')
        self.assertNotEqual(BASE.read_bytes(),CANDIDATE.read_bytes())

if __name__=='__main__':unittest.main(verbosity=2)
