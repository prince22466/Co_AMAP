"""Small deterministic tests for projected room-flow trim."""
import unittest
import numpy as np
from demand_trim import trim_flow


class DemandTrimTests(unittest.TestCase):
    def data(self):
        x = np.array([296.3, 296.95, 296.4, 296.4, 296.9])
        air = np.array([.22, .30, .12, .30, .30])
        return dict(
            air=air, floor=.12, supply=np.ones(5)*285., current=x,
            idle=np.array([296.9,297.35,296.9,296.9,297.70]),
            measured=x, delta=np.array([-.02,.08,.2,.3,.3]),
            gain=np.ones(5)*.30, memory=np.ones(5)*.50, sigma=np.ones(5)*.1,
            lo=294., hi=297.,
        )

    def test_only_stable_room_with_headroom_changes(self):
        a = self.data()
        new, eligibility, _ = trim_flow(**a)
        np.testing.assert_array_equal(eligibility, [True,False,False,False,False])
        np.testing.assert_allclose(new, [.2,.3,.12,.3,.3], rtol=0.0, atol=1e-12)

    def test_no_trim_for_non_cooling_supply(self):
        a = self.data()
        a["supply"] = np.ones(5) * 298
        new, eligibility, _ = trim_flow(**a)
        np.testing.assert_array_equal(new, a["air"])
        self.assertFalse(eligibility.any())

    def test_material_trim_requires_persistent_margin(self):
        a = self.data()
        a["air"][0] = .30
        new, eligibility, _ = trim_flow(**a)
        self.assertTrue(eligibility[0])
        np.testing.assert_array_equal(new, a["air"])


if __name__ == "__main__":
    unittest.main()
