"""Offline unit-level guard semantics and integration via actual policy actor."""
from pathlib import Path
import unittest
import os
import numpy as np
import gateway_fixture as t

PARENT = Path(os.environ['V75_TIMING_PARENT'])
GUARD = Path(__file__).with_name('feedback_guard.py')

class FeedbackTests(unittest.TestCase):
    def test_preupdate_error_mask_and_switch(self):
        with t.gateway(PARENT,'guard') as g:
            exec(compile(GUARD.read_text(),str(GUARD),'exec'),g[2].__dict__)
            fn=g[2].v75_feedback_support
            np.testing.assert_array_equal(fn([295.,295.],[294.9,294.5],[.1,.1],False,2),[True,False])
            np.testing.assert_array_equal(fn([295.,295.],[294.9,294.5],[.1,.1],True,2),[False,False])
            np.testing.assert_array_equal(fn([295.,295.],None,[.1,.1],False,2),[False,False])
            np.testing.assert_array_equal(fn([295.,295.],[295.,295.],[float('nan'),-.1],False,2),[False,False])
            np.testing.assert_array_equal(fn([295.,295.],[295.],[.1,.1],False,2),[False,False])
            # Existing actor is still constructed through organizer gateway.
            # Parent computes exactly the same thermal model; extra support
            # metadata must reflect its actual preupdate error (not updated sigma).
            t.call(g,t.obs(72),True)
            a=g[0]._policy.actor;r=a.response
            self.assertTrue(hasattr(r,'prev_current'))
            r.prev_current=np.array([294.9,294.5]);r.sigma=np.array([.1,.1])
            # A large predictor residual can update the native uncertainty;
            # guard must already have made its decision using former sigma.
            r.predict(np.array([295.,295.]),outdoor=np.array([290.,290.]))
            np.testing.assert_array_equal(g[2].v75_feedback_mask(a,2),[True,False])
            g[2].V75_FEEDBACK_GUARD=False
            np.testing.assert_array_equal(g[2].v75_feedback_mask(a,2),[True,True])

if __name__=='__main__':unittest.main(verbosity=2)
